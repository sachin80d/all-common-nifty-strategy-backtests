"""Chandelier exit flip — NIFTY near-month futures, always in, 15-minute bars.

Rules (defaults in strategy.json):
    Lines : long line = highest close (USE_CLOSE_EXTREMES; else high) of the last ATR_PERIOD (22) bars −
            MULTIPLIER (3) × Wilder ATR(22); short line = lowest close + 3 × ATR. Each ratchets in the trade's
            favour while the previous close stays on its side (the usual Chandelier Exit indicator).
    Signal: a bar closing above the previous bar's short line turns the trend up; below the previous long
            line, down. Stop-and-reverse at the next trade; always in (the first trade at the window's
            first bar in the current trend). ZLSMA_FILTER (off).
    Roll  : fut_common.run_schedule (expiry day closed at ROLL_TIME 15:15, reopened next session).

The source also holds the carried side for the first 22 bars of each new contract; here the bars are
NIFTY_F1's continuous series, so roll jumps are part of the indicator (as for the other 15-min systems).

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
    name: str = 'chandelier_exit_flip'
    atr_period: int = int(os.environ.get('ATR_PERIOD', 22))
    multiplier: float = float(os.environ.get('MULTIPLIER', 3.0))
    use_close_extremes: bool = os.environ.get('USE_CLOSE_EXTREMES', '1') != '0'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 15))
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def chandelier(b, n, mult, use_close):
    a = ta.atr(b, n).values
    hi = (b.Close if use_close else b.High).rolling(n).max().values
    lo = (b.Close if use_close else b.Low).rolling(n).min().values
    c = b.Close.values
    ls, ss = hi - mult * a, lo + mult * a
    d = np.ones(len(b), dtype=int)
    for i in range(1, len(b)):
        if np.isfinite(ls[i - 1]) and c[i - 1] > ls[i - 1]:
            ls[i] = max(ls[i], ls[i - 1])
        if np.isfinite(ss[i - 1]) and c[i - 1] < ss[i - 1]:
            ss[i] = min(ss[i], ss[i - 1])
        d[i] = 1 if c[i] > ss[i - 1] else -1 if c[i] < ls[i - 1] else d[i - 1]
    return pd.Series(d, index=b.index)


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=20)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    dirn = chandelier(b, cfg.atr_period, cfg.multiplier, cfg.use_close_extremes)
    w = b.index.date >= start
    first = np.argmax(w)
    sched = [(b.index[first], int(dirn.iloc[first - 1]), 'entry')]
    for i in range(first, len(b)):
        if dirn.iloc[i] != dirn.iloc[i - 1]:
            sched.append((b.close_ts.iloc[i], int(dirn.iloc[i]), 'chandelier flip'))
    return fc.run_schedule(m1[m1.index.date >= start], sched, CHARGES, cfg.lot_mode, cfg.roll_time)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
