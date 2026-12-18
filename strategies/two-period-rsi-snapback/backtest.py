"""RSI(2) pullback — NIFTY near-month futures, long and short, adds up to 3 lots, positional.

Rules (defaults in strategy.json):
    Signal: RSI(RSI_PERIOD 2) of NIFTY_F1 daily closes (Wilder); every action at the next session's
            first trade.
    Entry : RSI < LONG_TH (5) → buy 1; RSI > SHORT_TH (95) → sell 1. TREND_FILTER (off) would allow
            longs only above the TREND_SMA (200)-day average, shorts only below.
    Add   : each further close with RSI beyond the entry threshold adds 1, up to MAX_LOTS (3).
    Exit  : long when RSI ≥ EXIT_LEVEL (50), short when ≤ 50; the same open may start the opposite
            trade if that day's RSI is extreme the other way. Roll / end: fut_common.run_schedule.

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
    name: str = 'rsi2_pullback'
    rsi_period: int = int(os.environ.get('RSI_PERIOD', 2))
    long_th: float = float(os.environ.get('LONG_TH', 5))
    short_th: float = float(os.environ.get('SHORT_TH', 95))
    exit_level: float = float(os.environ.get('EXIT_LEVEL', 50))
    max_lots: int = int(os.environ.get('MAX_LOTS', 3))
    trend_filter: bool = os.environ.get('TREND_FILTER', '0') == '1'
    trend_sma: int = int(os.environ.get('TREND_SMA', 200))
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=400)) & (m1.index.date <= end)]
    d = ta.daily(m1)
    r = ta.rsi(d.Close, cfg.rsi_period)
    sma = ta.sma(d.Close, cfg.trend_sma)
    first = m1.groupby(m1.index.date).apply(lambda g: g.index[0])
    days = list(first.index)
    sched, n = [], 0
    for t in d.index[d.index.date >= start]:
        k = days.index(t.date())
        if k + 1 >= len(days):
            break
        nx, v, c = first[days[k + 1]], r[t], d.Close[t]
        okl = not cfg.trend_filter or c > sma[t]
        oks = not cfg.trend_filter or c < sma[t]
        new = n
        if n > 0 and v >= cfg.exit_level:
            new = 0
        if n < 0 and v <= cfg.exit_level:
            new = 0
        if v < cfg.long_th and okl and new >= 0:
            new = min(cfg.max_lots, new + 1)
        elif v > cfg.short_th and oks and new <= 0:
            new = max(-cfg.max_lots, new - 1)
        if new != n:
            sched.append((nx, new, 'RSI back to 50' if new == 0 or (new > 0) != (n > 0) and n else 'signal'))
            n = new
    return fc.run_schedule(m1[m1.index.date >= start], sched, CHARGES, cfg.lot_mode, cfg.roll_time)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
