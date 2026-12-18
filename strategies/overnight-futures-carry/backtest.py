"""NIFTY futures overnight hold (BTST) — buy at 15:15, sell at the next session's 09:16.

Rules (defaults in strategy.json):
    Entry : every session at ENTRY_TIME (15:15) buy 1 near-month future (on the monthly expiry day,
            the next month's contract).
    Exit  : EXIT_TIME (09:16) the next session. No stop, no target. A night whose next session has
            no futures bars is skipped.

Prices: the open of the 15:15 / 09:16 bars of the back-adjusted rolled future (fut_common.load_adjusted),
which prices an expiry-day entry as the next month's contract.

    python backtest.py 2021-10-01 2026-09-30
"""
import datetime
import os
import sys
from dataclasses import dataclass

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'nifty_futures_overnight_hold_btst'
    entry_time: str = os.environ.get('ENTRY_TIME', '15:15')
    exit_time: str = os.environ.get('EXIT_TIME', '09:16')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1, _ = fc.load_adjusted()
    m1 = m1[(m1.index.date >= start) & (m1.index.date <= end + datetime.timedelta(days=7))]
    days = sorted(set(m1.index.date))
    cal = sorted(set(fc.load('NIFTY').index.date) | set(days))      # every session, futures bars or not
    trades = []
    for d, n in zip(days, days[1:]):
        if d > end:
            break
        if [x for x in cal if d < x < n]:
            continue                                                # the next session has no futures bars
        e, et = fc.price_at(m1, pd.Timestamp(f'{d} {cfg.entry_time}'))
        x, xt = fc.price_at(m1, pd.Timestamp(f'{n} {cfg.exit_time}'))
        if e is None or x is None or et.date() != d:
            continue
        trades.append(fc.trade_row(CHARGES, et, xt, 1, e, x, f'next session {cfg.exit_time}', fc.lot(d, cfg.lot_mode)))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
