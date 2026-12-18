"""Keltner channel breakout with an EMA-200 filter, middle-band exit — NIFTY near-month futures, positional.

Rules (defaults in strategy.json): BAR_MINUTES (15) bars of NIFTY_F1, continuous; channel = EMA(KC_EMA 20) ±
KC_ATR_MULT (2) × ATR(KC_ATR 10). A fresh close above the upper band (and above EMA(TREND_EMA 200), TREND_FILTER) buys at the next trade;
a fresh close below the lower band (and below the EMA) sells. EXIT_MODE midband: a close back through the middle band exits at the next
trade (and may open the other side). One position at a time. Rolls via fut_common.run_schedule (MODE positional).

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
    name: str = 'keltner_breakout_ema200_midband_exit'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 15))
    kc_ema: int = int(os.environ.get('KC_EMA', 20))
    kc_atr: int = int(os.environ.get('KC_ATR', 10))
    kc_atr_mult: float = float(os.environ.get('KC_ATR_MULT', 2.0))
    trend_filter: bool = os.environ.get('TREND_FILTER', '1') != '0'
    trend_ema: int = int(os.environ.get('TREND_EMA', 200))
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=30)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    mid, a, tr = ta.ema(b.Close, cfg.kc_ema), ta.atr(b, cfg.kc_atr), ta.ema(b.Close, cfg.trend_ema)
    up, lo = mid + cfg.kc_atr_mult * a, mid - cfg.kc_atr_mult * a
    c = b.Close
    sched, pos = [], 0
    for i in range(1, len(b)):
        ct = b.close_ts.iloc[i]
        if ct.date() < start:
            continue
        if pos > 0 and c.iloc[i] < mid.iloc[i]:
            pos = 0; sched.append((ct, 0, 'close through middle band'))
        elif pos < 0 and c.iloc[i] > mid.iloc[i]:
            pos = 0; sched.append((ct, 0, 'close through middle band'))
        if pos == 0:
            if c.iloc[i] > up.iloc[i] and not c.iloc[i - 1] > up.iloc[i - 1] and (not cfg.trend_filter or c.iloc[i] > tr.iloc[i]):
                pos = 1; sched.append((ct, 1, 'entry'))
            elif c.iloc[i] < lo.iloc[i] and not c.iloc[i - 1] < lo.iloc[i - 1] and (not cfg.trend_filter or c.iloc[i] < tr.iloc[i]):
                pos = -1; sched.append((ct, -1, 'entry'))
    return fc.run_schedule(m1[m1.index.date >= start], sched, CHARGES, cfg.lot_mode, cfg.roll_time)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
