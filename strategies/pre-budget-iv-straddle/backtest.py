"""Pre-Budget long ATM straddle, sold the session before the speech — NIFTY options, positional.

Rules (defaults in strategy.json): BUDGET_DATES (the source's 2024-02-01, 2024-07-23, 2025-02-01, 2026-02-01 plus
2022-02-01 and 2023-02-01 for the 5-year window); the event session is that date or the next session if the market is shut. At
ENTRY_TIME (15:20), ENTRY_DAYS_BEFORE (5) sessions before the event session, buy the ATM call and put (strike nearest the parity forward)
of the nearest expiry that expires AFTER the event session (EXPIRY nearest), 1 lot each; sell at EXIT_TIME (15:20) on the session before
the event (EXIT_DAY day_before). No stop. The options lake keeps the nearest two expiries per session, so a Budget whose next post-event
expiry was third-nearest at entry is skipped (printed).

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

import pos_options as po                      # noqa: E402


@dataclass
class Config:
    name: str = 'budget_pre_event_long_straddle'
    budget_dates: str = os.environ.get('BUDGET_DATES', '2022-02-01,2023-02-01,2024-02-01,2024-07-23,2025-02-01,2026-02-01')
    entry_days_before: int = int(os.environ.get('ENTRY_DAYS_BEFORE', 5))
    entry_time: str = os.environ.get('ENTRY_TIME', '15:20')
    exit_day: str = os.environ.get('EXIT_DAY', 'day_before')
    exit_time: str = os.environ.get('EXIT_TIME', '15:20')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    sess = io.sessions(start - datetime.timedelta(days=20), end + datetime.timedelta(days=20))
    trades = []
    for b in sorted(datetime.date.fromisoformat(x) for x in cfg.budget_dates.split(',') if x):
        ev = next((x for x in sess if x >= b), None)
        if ev is None:
            continue
        k = sess.index(ev)
        d = sess[k - cfg.entry_days_before]
        x = sess[k - 1] if cfg.exit_day == 'day_before' else ev
        if not (start <= d <= end):
            continue
        lab = next((l for l in io.lx().get(d, []) if (io.last_session(l) or l) > ev), None)
        day = io.Day(d, label=lab) if lab else None
        if day is None or not day.ok:
            print(f'  skipped {b}: the post-event expiry {lab} is not stored on {d}'); continue
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        K = day.atm(ts)
        legs = {'C': (day.sym(K, 'CE'), 1), 'P': (day.sym(K, 'PE'), 1)}
        ent = {k_: day.at(s, ts) for k_, (s, _) in legs.items()}
        if any(not v for v in ent.values()):
            print(f'  skipped {b}: no entry price'); continue
        r = po.walk(legs, ent, ts, pd.Timestamp(f'{x} {cfg.exit_time}'), time_reason='before Budget' if cfg.exit_day == 'day_before' else 'event day')
        if r is None:
            print(f'  skipped {b}: exit could not be priced'); continue
        qty = fc.lot(d, cfg.lot_mode)
        E, X = sum(ent.values()), sum(r['exit_px'].values())
        gross = (X - E) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=X * qty, buy=E * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='long', exit_reason=r['reason'], strike=K, expiry=day.expiry,
                           qty=qty, orders=4, entry_px=round(E, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip,
                           brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(E * qty)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
