"""IV term-structure inversion → ATM double calendar (sell near week, buy next week) — NIFTY weekly options, positional.

Rules (defaults in strategy.json): at ENTRY_TIME (15:15) each session, ratio = ATM IV of the nearest weekly / ATM
IV of the next weekly (Black-76, mean of the ATM call and put IV, each expiry on its own parity forward; closes of the bar ending at
15:15). ratio ≥ RATIO_ENTRY (1.1) and the nearest weekly ≥ MIN_NEAR_SESSIONS (2) sessions away (sessions after today up to its last
one): sell the near ATM call and put, buy the next weekly's call and put at the same strike, 1 lot each; one position at a time. Stop: lost
STOP_PCT (50) % of the net debit (every minute's open value, pos_options.walk on_opens). Target: at EXIT_CHECK_TIME (15:10) each later session the ratio (bar
ending 15:10) ≤ RATIO_EXIT (1.0) closes it then. Exit: EXIT_TIME (15:15), EXIT_SESSIONS_BEFORE (1) session before the near expiry.

    python backtest.py 2021-10-01 2026-09-30
"""
import datetime
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import intra_options as io                    # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)

import pos_options as po                      # noqa: E402
from greeks import b76_iv, years_to           # noqa: E402


@dataclass
class Config:
    name: str = 'iv_term_structure_inversion_calendar'
    entry_time: str = os.environ.get('ENTRY_TIME', '15:15')
    ratio_entry: float = float(os.environ.get('RATIO_ENTRY', 1.1))
    ratio_exit: float = float(os.environ.get('RATIO_EXIT', 1.0))
    min_near_sessions: int = int(os.environ.get('MIN_NEAR_SESSIONS', 2))
    stop_pct: float = float(os.environ.get('STOP_PCT', 50))
    exit_check_time: str = os.environ.get('EXIT_CHECK_TIME', '15:10')
    exit_sessions_before: int = int(os.environ.get('EXIT_SESSIONS_BEFORE', 1))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def atm_iv(day, ts, k=None):
    F = day.fwd(ts)
    if F is None:
        return None, None
    k = k or day.atm(ts)
    t = ts - pd.Timedelta(minutes=1)
    if t not in day.close.index:
        return None, None
    row = day.close.loc[t]
    c, p = row.get(day.sym(k, 'CE'), np.nan), row.get(day.sym(k, 'PE'), np.nan)
    if not (np.isfinite(c) and np.isfinite(p)):
        return None, None
    T = years_to(ts, day.expiry)
    v = (b76_iv(F, k, T, c, 'CE') + b76_iv(F, k, T, p, 'PE')) / 2
    return (v if np.isfinite(v) else None), k


def ratio(d, ts):
    labs = io.labels_from(d)
    if len(labs) < 2:
        return None, None, None
    near, nxt = io.Day(d, label=labs[0]), io.Day(d, label=labs[1])
    if not (near.ok and nxt.ok):
        return None, None, None
    a, k = atm_iv(near, ts)
    b, _ = atm_iv(nxt, ts, k) if k in nxt.strikes else (None, None)
    if not a or not b:
        return None, None, None
    return a / b, near, nxt


def run_period(cfg, start, end):
    all_days = io.sessions(start - datetime.timedelta(days=10), end + datetime.timedelta(days=20))
    trades, free = [], start
    for d in io.sessions(start, end):
        if d < free:
            continue
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        r, near, nxt = ratio(d, ts)
        if r is None or r < cfg.ratio_entry:
            continue
        left = [x for x in all_days if d < x <= near.expiry]
        if len(left) < cfg.min_near_sessions:
            continue
        k = near.atm(ts)
        if k not in nxt.strikes:
            continue
        legs = {'SC': (near.sym(k, 'CE'), -1), 'SP': (near.sym(k, 'PE'), -1), 'LC': (nxt.sym(k, 'CE'), 1), 'LP': (nxt.sym(k, 'PE'), 1)}
        entry = {key: (near if key[0] == 'S' else nxt).at(s, ts) for key, (s, _) in legs.items()}
        if any(not v for v in entry.values()):
            continue
        debit = entry['LC'] + entry['LP'] - entry['SC'] - entry['SP']
        if debit <= 0:
            continue
        xd = left[-1 - cfg.exit_sessions_before] if len(left) > cfg.exit_sessions_before else d
        t_end, why = pd.Timestamp(f'{xd} {cfg.exit_time}'), 'before near expiry'
        for x in [y for y in all_days if d < y <= xd]:
            rr = ratio(x, pd.Timestamp(f'{x} {cfg.exit_check_time}'))[0]
            if rr is not None and rr <= cfg.ratio_exit:
                t_end, why = pd.Timestamp(f'{x} {cfg.exit_check_time}'), 'ratio back to contango'; break
        if t_end <= ts:
            continue
        res = po.walk(legs, entry, ts, t_end, stop_value=-debit + cfg.stop_pct / 100 * debit, stop_reason='stop (debit share)', time_reason=why, on_opens=True)
        if res is None:
            continue
        x = res['exit_px']
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum(-sgn * (entry[key] - x[key]) for key, (_, sgn) in legs.items()) * qty
        sell = (entry['SC'] + entry['SP'] + x['LC'] + x['LP']) * qty
        buy = (x['SC'] + x['SP'] + entry['LC'] + entry['LP']) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=8, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=res['exit_ts'], side='long', exit_reason=res['reason'], strike=k, ratio=round(r, 3),
                           qty=qty, orders=8, entry_px=round(debit, 2), exit_px=round(x['LC'] + x['LP'] - x['SC'] - x['SP'], 2),
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=65_000))
        free = res['exit_ts'].date() + datetime.timedelta(days=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
