"""Donchian 20-day breakout — NIFTY near-month futures, long only, positional.

Rules (defaults in strategy.json):
    Channel: daily NIFTY_F1 bars; upper = highest high of the PERIOD (20) sessions before the bar,
            lower = lowest low of the EXIT_PERIOD (20) sessions before it.
    Entry : a daily close crosses above the upper channel (previous close was not above its own) →
            buy 1 at the next session's first trade.
    Exit  : a daily close below the lower channel → sell at the next session's first trade.
    Roll  : expiry day: closed at ROLL_TIME (15:15), re-bought at the next session's first trade
            (fut_common.run_schedule). End: closed at the window's last bar.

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
import ta                                     # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'donchian_20_breakout_daily'
    period: int = int(os.environ.get('PERIOD', 20))
    exit_period: int = int(os.environ.get('EXIT_PERIOD', 20))
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def next_open(m1, d):
    i = m1.index.searchsorted(pd.Timestamp(d) + pd.Timedelta(days=1))
    return m1.index[i] if i < len(m1) else None


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=60)) & (m1.index.date <= end)]
    d = ta.daily(m1)
    up = d.High.rolling(cfg.period).max().shift()
    lo = d.Low.rolling(cfg.exit_period).min().shift()
    sched, long_ = [], False
    for t in d.index[d.index.date >= start]:
        c, pc, pu = d.Close[t], d.Close.shift()[t], up.shift()[t]
        nx = next_open(m1, t.date())
        if nx is None:
            break
        if not long_ and c > up[t] and not pc > pu:
            sched.append((nx, 1, 'entry')); long_ = True
        elif long_ and c < lo[t]:
            sched.append((nx, 0, f'close below {cfg.exit_period}-day low')); long_ = False
    m1 = m1[m1.index.date >= start]
    return fc.run_schedule(m1, sched, CHARGES, cfg.lot_mode, cfg.roll_time)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
