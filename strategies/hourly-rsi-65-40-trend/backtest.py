"""RSI momentum 65 / 40 on hourly bars — NIFTY near-month futures, long only, positional.

Rules (defaults in strategy.json):
    Bars  : BAR_MINUTES (60) bars of NIFTY_F1 anchored at 09:15 (the session's last bar is short),
            continuous across sessions; RSI(RSI_PERIOD 14), Wilder.
    Entry : a bar closes with RSI above ENTRY_LEVEL (65) after the previous bar was at / below it →
            buy 1 at the next trade after the close (the next session's first when it was the last bar).
    Exit  : a bar closes with RSI below EXIT_LEVEL (40) → sell at the next trade. No stop / target.
    Only crosses inside the window are traded. Roll / end: fut_common.run_schedule (expiry day
    closed at ROLL_TIME 15:15, reopened next session while still long).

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
    name: str = 'rsi_momentum_65_40_hourly'
    rsi_period: int = int(os.environ.get('RSI_PERIOD', 14))
    entry_level: float = float(os.environ.get('ENTRY_LEVEL', 65))
    exit_level: float = float(os.environ.get('EXIT_LEVEL', 40))
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 60))
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=40)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    r = ta.rsi(b.Close, cfg.rsi_period)
    sched, long_ = [], False
    for i in range(1, len(b)):
        if b.index[i].date() < start:
            continue
        ct = b.close_ts.iloc[i]
        if not long_ and r.iloc[i] > cfg.entry_level and r.iloc[i - 1] <= cfg.entry_level:
            sched.append((ct, 1, 'entry')); long_ = True
        elif long_ and r.iloc[i] < cfg.exit_level:
            sched.append((ct, 0, f'RSI below {cfg.exit_level:g}')); long_ = False
    return fc.run_schedule(m1[m1.index.date >= start], sched, CHARGES, cfg.lot_mode, cfg.roll_time)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
