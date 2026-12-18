"""Overnight credit spread on the richer-skew side, 15:20 → 09:20 — NIFTY weekly options.

Rules (defaults in strategy.json; SIDE_MODE skew): every session at ENTRY_TIME (15:20) on the nearest weekly that
does not expire today, nor (AVOID_EXPIRY_MORNING) on the next session — then the following weekly. Black-76 IV of the call and the put
nearest SKEW_DELTA (0.25) |delta| (OTM strikes, closes of the bar ending at 15:20, parity forward); the richer side is sold: put richer →
bull put spread, call richer → bear call spread — sell the option nearest SHORT_DELTA (0.2), buy the one WING_STRIKES (4) listed strikes
further out; 1 lot each. No stop. Exit at EXIT_TIME (09:20) on the next session (the open of that minute). SIDE_MODE rsi is not
implemented.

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
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)

from greeks import b76_delta, b76_iv, years_to   # noqa: E402


@dataclass
class Config:
    name: str = 'overnight_credit_spread_1520_0920'
    entry_time: str = os.environ.get('ENTRY_TIME', '15:20')
    exit_time: str = os.environ.get('EXIT_TIME', '09:20')
    side_mode: str = os.environ.get('SIDE_MODE', 'skew')
    skew_delta: float = float(os.environ.get('SKEW_DELTA', 0.25))
    short_delta: float = float(os.environ.get('SHORT_DELTA', 0.2))
    wing_strikes: int = int(os.environ.get('WING_STRIKES', 4))
    avoid_expiry_morning: bool = os.environ.get('AVOID_EXPIRY_MORNING', '1') != '0'
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def by_delta(day, ts, F, typ, target):
    t = ts - pd.Timedelta(minutes=1)
    if t not in day.close.index:
        return None
    row = day.close.loc[t]
    T = years_to(ts, day.expiry)
    best = None
    for k in day.strikes:
        if (typ == 'CE' and k <= F) or (typ == 'PE' and k >= F):
            continue
        px = row.get(day.sym(k, typ), np.nan)
        if not np.isfinite(px):
            continue
        dl = b76_delta(F, k, T, px, typ)
        if np.isfinite(dl) and (best is None or abs(abs(dl) - target) < best[0]):
            best = (abs(abs(dl) - target), k, px, b76_iv(F, k, T, px, typ))
    return best


def run_period(cfg, start, end):
    assert cfg.side_mode == 'skew'
    sess = io.sessions(start - datetime.timedelta(days=5), end + datetime.timedelta(days=10))
    trades = []
    for d in [x for x in sess if start <= x <= end]:
        nx = sess[sess.index(d) + 1] if sess.index(d) + 1 < len(sess) else None
        if nx is None:
            break
        labs = [l for l in io.lx().get(d, []) if (io.last_session(l) or l) > d and not (cfg.avoid_expiry_morning and (io.last_session(l) or l) == nx)]
        if not labs:
            continue
        day = io.Day(d, label=labs[0])
        if not day.ok:
            continue
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        F = day.fwd(ts)
        if F is None:
            continue
        c, p = by_delta(day, ts, F, 'CE', cfg.skew_delta), by_delta(day, ts, F, 'PE', cfg.skew_delta)
        if not c or not p:
            continue
        typ = 'PE' if p[3] > c[3] else 'CE'
        sh = by_delta(day, ts, F, typ, cfg.short_delta)
        if not sh:
            continue
        i = day.strikes.index(sh[1])
        j = i - cfg.wing_strikes if typ == 'PE' else i + cfg.wing_strikes
        if not 0 <= j < len(day.strikes):
            continue
        ss, sl = day.sym(sh[1], typ), day.sym(day.strikes[j], typ)
        es, el = day.at(ss, ts), day.at(sl, ts)
        if not es or not el:
            continue
        nday = io.Day(nx, label=labs[0])
        tx = pd.Timestamp(f'{nx} {cfg.exit_time}')
        xs, xl = (nday.at(ss, tx), nday.at(sl, tx)) if nday.ok else (None, None)
        if xs is None or xl is None:
            print(f'  {d}: no 09:20 price next session'); continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = ((es - xs) + (xl - el)) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=(es + xl) * qty, buy=(xs + el) * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=tx, side='bull put' if typ == 'PE' else 'bear call', exit_reason='next-day 09:20',
                           short=ss, long=sl, qty=qty, orders=4, entry_px=round(es - el, 2), exit_px=round(xs - xl, 2), gross_pnl=round(gross, 2),
                           slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=65_000))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
