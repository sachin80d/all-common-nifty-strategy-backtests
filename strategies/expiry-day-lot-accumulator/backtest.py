"""Accumulate one more lot of NIFTY futures at every monthly expiry; never sell.

Rules (defaults in strategy.json; BUY_DAY monthly_expiry): on every F1 roll day (the monthly futures expiry) buy
LOTS_PER_MONTH (1) more lot. The expiring contract is useless, so the next month is bought — without next-month 1-min data before Aug
2026 that is the next session's first print. Every lot is held to the end: at each expiry's last print all lots close ('roll') and are
bought again at the next session's first print (fut_common.run_schedule, roll at the last minute). Everything closes at the last print
of the test ('end of test'). first_trading_day / expiry_minus_1 are not implemented.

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
import ta                                     # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'monthly_expiry_day_accumulation'
    buy_day: str = os.environ.get('BUY_DAY', 'monthly_expiry')
    lots_per_month: int = int(os.environ.get('LOTS_PER_MONTH', 1))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    assert cfg.buy_day == 'monthly_expiry'
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start) & (m1.index.date <= end)]
    rolls = sorted(r for r in fc.f1_roll_days() if start <= r <= end)
    days = sorted(set(m1.index.date))
    sched, n = [], 0
    for r in rolls:
        k = days.index(r)
        if k + 1 >= len(days):
            break
        n += cfg.lots_per_month
        sched.append((m1[m1.index.date == days[k + 1]].index[0], n, 'buy'))
    return fc.run_schedule(m1, sched, CHARGES, cfg.lot_mode, roll_time='15:29')


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
