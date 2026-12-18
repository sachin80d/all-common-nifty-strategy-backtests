"""Heikin-Ashi Supertrend (median midpoint), always in — NIFTY near-month futures, positional.

Rules (defaults in strategy.json): BAR_MINUTES (5) Heikin-Ashi bars of the back-adjusted rolled future; midpoint =
the MEDIAN_LEN (3)-bar rolling median of (HA high + HA low) / 2; ATR(ATR_PERIOD 6) of the HA bars; bands = midpoint ± MULTIPLIER (6) × ATR
with the final-band ratchet; an HA close above the upper band flips up, below the lower down. Stop-and-reverse at the next real trade,
always in from the first flip. Held through rolls (fut_common.run_schedule carry=True).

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
    name: str = 'heikin_ashi_supertrend'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    atr_period: int = int(os.environ.get('ATR_PERIOD', 6))
    multiplier: float = float(os.environ.get('MULTIPLIER', 6.0))
    median_len: int = int(os.environ.get('MEDIAN_LEN', 3))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1, _ = fc.load_adjusted()
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=15)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    ha = ta.heikin_ashi(b)
    midp = ((ha.High + ha.Low) / 2).rolling(cfg.median_len).median().values
    a = ta.atr(ha, cfg.atr_period).values
    c = ha.Close.values
    up, lo = midp + cfg.multiplier * a, midp - cfg.multiplier * a
    d = np.zeros(len(b), dtype=int)
    for i in range(1, len(b)):
        if not np.isfinite(up[i - 1]):
            continue
        if c[i] > up[i - 1]:
            d[i] = 1
        elif c[i] < lo[i - 1]:
            d[i] = -1
        else:
            d[i] = d[i - 1]
            if d[i] > 0 and lo[i] < lo[i - 1]:
                lo[i] = lo[i - 1]
            if d[i] < 0 and up[i] > up[i - 1]:
                up[i] = up[i - 1]
    sched = [(b.close_ts.iloc[i], int(d[i]), 'HA Supertrend flip') for i in range(1, len(b))
             if d[i] != d[i - 1] and d[i] != 0 and b.close_ts.iloc[i].date() >= start]
    return fc.run_schedule(m1[m1.index.date >= start], sched, CHARGES, cfg.lot_mode, carry=True)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
