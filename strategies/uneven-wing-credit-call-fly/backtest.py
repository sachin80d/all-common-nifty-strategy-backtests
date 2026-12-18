"""Weekly broken-wing call butterfly for a credit, 2 sessions before expiry — NIFTY weekly options, positional.

Rules (defaults in strategy.json; SIDE call): at ENTRY_TIME (15:00) on the session ENTRY_DTE_TRADING_DAYS (2)
sessions before the nearest weekly's last session: buy 1 call at K, sell 2 at K + NARROW_WING (200), buy 1 at K + 200 + WIDE_WING (300).
K starts at the ATM strike (nearest the parity forward) and moves one listed strike out until the three legs take in ≥ MIN_CREDIT (0.5)
points (≤ MAX_SHIFT_STRIKES 12 moves); no credit, no trade. Skipped when ATM IV (Black-76, mean of call and put) < MIN_ATM_IV (9) % or
the expiry week contains an EVENT_DATES date (the source's list covers Oct-25..Oct-26 only; earlier years have no event skip). Stop: the
position has lost STOP_PCT_OF_MAX_LOSS (50) % of max loss = (300 − 200) − credit points (each minute's open value, pos_options.walk on_opens).
Exit EXIT_TIME (15:15) on the expiry day. SIDE put (the mirror) is not implemented.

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
    name: str = 'weekly_broken_wing_call_butterfly_credit'
    side: str = os.environ.get('SIDE', 'call')
    entry_time: str = os.environ.get('ENTRY_TIME', '15:00')
    entry_dte_trading_days: int = int(os.environ.get('ENTRY_DTE_TRADING_DAYS', 2))
    narrow_wing: int = int(os.environ.get('NARROW_WING', 200))
    wide_wing: int = int(os.environ.get('WIDE_WING', 300))
    min_credit: float = float(os.environ.get('MIN_CREDIT', 0.5))
    max_shift_strikes: int = int(os.environ.get('MAX_SHIFT_STRIKES', 12))
    min_atm_iv: float = float(os.environ.get('MIN_ATM_IV', 9.0))
    stop_pct_of_max_loss: float = float(os.environ.get('STOP_PCT_OF_MAX_LOSS', 50))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    event_dates: str = os.environ.get('EVENT_DATES', '2025-10-01,2025-12-05,2026-02-01,2026-02-06,2026-04-08,2026-06-05,2026-08-05,2026-10-07')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    assert cfg.side == 'call', 'only SIDE=call is implemented'
    events = [datetime.date.fromisoformat(x) for x in cfg.event_dates.split(',') if x]
    all_days = io.sessions(start - datetime.timedelta(days=10), end + datetime.timedelta(days=20))
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok:
            continue
        j = all_days.index(d)
        if j + cfg.entry_dte_trading_days >= len(all_days) or all_days[j + cfg.entry_dte_trading_days] != day.expiry:
            continue
        wk0 = day.expiry - datetime.timedelta(days=6)
        if any(wk0 <= e <= day.expiry for e in events):
            continue
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        F, katm = day.fwd(ts), day.atm(ts)
        if F is None:
            continue
        T = years_to(ts, day.expiry)
        c0, p0 = day.at(day.sym(katm, 'CE'), ts), day.at(day.sym(katm, 'PE'), ts)
        if not c0 or not p0:
            continue
        iv = 50 * (b76_iv(F, katm, T, c0, 'CE') + b76_iv(F, katm, T, p0, 'PE'))
        if not np.isfinite(iv) or iv < cfg.min_atm_iv:
            continue
        i0 = day.strikes.index(katm)
        pick = None
        for sh in range(cfg.max_shift_strikes + 1):
            if i0 + sh >= len(day.strikes):
                break
            K = day.strikes[i0 + sh]
            px = [day.at(day.sym(k, 'CE'), ts) for k in (K, K + cfg.narrow_wing, K + cfg.narrow_wing + cfg.wide_wing)]
            if any(not v for v in px):
                continue
            cr = 2 * px[1] - px[0] - px[2]
            if cr >= cfg.min_credit:
                pick = (K, px, cr); break
        if pick is None:
            continue
        K, px, cr = pick
        legs = {'L1': (day.sym(K, 'CE'), 1), 'S': (day.sym(K + cfg.narrow_wing, 'CE'), -2), 'L2': (day.sym(K + cfg.narrow_wing + cfg.wide_wing, 'CE'), 1)}
        entry = {'L1': px[0], 'S': px[1], 'L2': px[2]}
        max_loss = (cfg.wide_wing - cfg.narrow_wing) - cr
        r = po.walk(legs, entry, ts, pd.Timestamp(f'{day.expiry} {cfg.exit_time}'), stop_value=cr + cfg.stop_pct_of_max_loss / 100 * max_loss,
                    stop_reason='stop (max-loss share)', time_reason='expiry', on_opens=True)
        if r is None:
            continue
        qty = fc.lot(d, cfg.lot_mode)
        x = r['exit_px']
        gross = (2 * (px[1] - x['S']) + (x['L1'] - px[0]) + (x['L2'] - px[2])) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=(2 * px[1] + x['L1'] + x['L2']) * qty, buy=(2 * x['S'] + px[0] + px[2]) * qty, orders=8, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='short', exit_reason=r['reason'], strike=K, atm_iv=round(iv, 2),
                           qty=qty, orders=8, entry_px=round(cr, 2), exit_px=round(2 * x['S'] - x['L1'] - x['L2'], 2), gross_pnl=round(gross, 2),
                           slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=65_000))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
