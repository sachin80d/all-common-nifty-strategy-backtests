"""Supertrend flip → reference-bar breakout, stop-and-reverse — NIFTY near-month futures, positional.

Rules (defaults in strategy.json):
    Bars  : BAR_MINUTES (15) bars of NIFTY_F1 from 09:15, continuous; Supertrend(ATR_PERIOD 10, MULTIPLIER 4).
    Entry : a flip up arms a reference = that bar's high; the first trade above it goes long (a buy-stop; a gap fills at its open),
            reversing a short. A flip down arms the bar's low → short below it. A newer flip replaces an un-triggered reference;
            until the reference trades the position is kept.
    Exit  : only the opposite breakout. MODE positional: rolls via fut_common.run_schedule.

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
    name: str = 'supertrend_flip_reference_breakout'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 15))
    atr_period: int = int(os.environ.get('ATR_PERIOD', 10))
    multiplier: float = float(os.environ.get('MULTIPLIER', 4.0))
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=20)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    dirn, _ = ta.supertrend(b, cfg.atr_period, cfg.multiplier)
    sched, ref, pos = [], None, 0
    flips = [(b.close_ts.iloc[i], int(dirn.iloc[i]), b.High.iloc[i] if dirn.iloc[i] > 0 else b.Low.iloc[i])
             for i in range(1, len(b)) if dirn.iloc[i] != dirn.iloc[i - 1]]
    fi = 0
    w = m1[m1.index.date >= start]
    for t, o, h, l in zip(w.index, w.Open.values, w.High.values, w.Low.values):
        while fi < len(flips) and flips[fi][0] <= t:
            ref = flips[fi][1:]
            fi += 1
        if ref is None or ref[0] == pos:
            continue
        side, lvl = ref
        if (side > 0 and h > lvl) or (side < 0 and l < lvl):
            sched.append((t, side, 'reference breakout', max(lvl, o) if side > 0 else min(lvl, o)))
            pos, ref = side, None
    return fc.run_schedule(w, sched, CHARGES, cfg.lot_mode, cfg.roll_time)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
