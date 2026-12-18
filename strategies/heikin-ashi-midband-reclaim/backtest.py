"""Heikin-Ashi Bollinger middle-band reclaim, stop-and-reverse — NIFTY near-month futures, positional.

Rules (defaults in strategy.json; MODE positional):
    Candles: BAR_MINUTES (15) Heikin-Ashi bars of the back-adjusted rolled future from 09:15; Bollinger(BB_PERIOD 20, BB_STD 2) of HA closes.
    Arm   : an HA low ≤ the lower band arms a long; an HA high ≥ the upper band arms a short.
    Entry : armed long, previous HA close below the middle and this one ≥ it → buy at the next real trade (reversing a short); short mirrors.
            A signal disarms its side.
    Stop  : the lowest real bar low from the touch to the signal (long; highest high for a short); after a stop, flat until the next signal.
    Exit  : the opposite signal. Held through rolls on the back-adjusted series (fut_common.run_schedule carry=True).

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
    name: str = 'heikin_ashi_bb_midline_reclaim'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 15))
    bb_period: int = int(os.environ.get('BB_PERIOD', 20))
    bb_std: float = float(os.environ.get('BB_STD', 2.0))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1, _ = fc.load_adjusted()
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=15)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    ha = ta.heikin_ashi(b)
    mid, up, lo = ta.bbands(ha.Close, cfg.bb_period, cfg.bb_std)
    sched, pos, stop = [], 0, None
    arm_l = arm_s = None                              # index of the touch bar
    w = m1[m1.index.date >= start]
    for i in range(1, len(b)):
        ct = b.close_ts.iloc[i]
        if pos and ct.date() >= start:                # stop inside this bar
            seg = w[(w.index >= b.index[i]) & (w.index < ct)]
            hit = seg[(seg.Low <= stop) if pos > 0 else (seg.High >= stop)]
            if len(hit):
                o = float(hit.Open.iloc[0])
                sched.append((hit.index[0], 0, 'stop (band-touch extreme)', min(stop, o) if pos > 0 else max(stop, o)))
                pos = 0
        if ha.Low.iloc[i] <= lo.iloc[i]:
            arm_l = i if arm_l is None else arm_l
        if ha.High.iloc[i] >= up.iloc[i]:
            arm_s = i if arm_s is None else arm_s
        sig = 0
        if arm_l is not None and ha.Close.iloc[i - 1] < mid.iloc[i - 1] and ha.Close.iloc[i] >= mid.iloc[i]:
            sig, st, arm_l = 1, float(b.Low.iloc[arm_l:i + 1].min()), None
        elif arm_s is not None and ha.Close.iloc[i - 1] > mid.iloc[i - 1] and ha.Close.iloc[i] <= mid.iloc[i]:
            sig, st, arm_s = -1, float(b.High.iloc[arm_s:i + 1].max()), None
        if sig and sig != pos and ct.date() >= start:
            sched.append((ct, sig, 'reverse (opposite signal)' if pos else 'entry'))
            pos, stop = sig, st
    return fc.run_schedule(w, sched, CHARGES, cfg.lot_mode, carry=True)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
