"""Daily MACD zero-cross, signal-candle breakout — NIFTY near-month futures, positional.

Rules (defaults in strategy.json):
    MACD  : EMA(FAST 12) − EMA(SLOW 26) of NIFTY_F1 daily closes. Bull regime from the close where it crosses
            above 0 (that day = the signal candle) until it crosses below; bear the mirror.
    Entry : on a later session, still in the regime as of the previous close, the first trade above the
            signal candle's high buys 1 (a buy-stop; a gap fills at its open); only the first breakout of a
            regime. SIDES both also sells below a bear signal candle's low.
    Stop  : the signal candle's low (long) / high (short), fill at it or the worse open.
    Exit  : MACD crosses back through 0 → out at the next session's first trade. Roll: fut_common.run_schedule.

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
    name: str = 'macd_zero_cross_signal_candle_breakout'
    fast: int = int(os.environ.get('FAST', 12))
    slow: int = int(os.environ.get('SLOW', 26))
    sides: str = os.environ.get('SIDES', 'both')
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=200)) & (m1.index.date <= end)]
    d = ta.daily(m1)
    line = ta.ema(d.Close, cfg.fast) - ta.ema(d.Close, cfg.slow)
    days = list(d.index.date)
    by_day = {k: g for k, g in m1.groupby(m1.index.date)}
    sched, i = [], 1
    while i < len(days):
        up = line.iloc[i] > 0 and line.iloc[i - 1] <= 0
        dn = line.iloc[i] < 0 and line.iloc[i - 1] >= 0
        if not (up or (dn and cfg.sides == 'both')):
            i += 1; continue
        side = 1 if up else -1
        hi, lo = d.High.iloc[i], d.Low.iloc[i]
        lvl, stop = (hi, lo) if side > 0 else (lo, hi)
        j, entry = i + 1, None
        while j < len(days) and (line.iloc[j - 1] > 0 if side > 0 else line.iloc[j - 1] < 0):
            g = by_day[days[j]]
            hit = g[(g.High > lvl) if side > 0 else (g.Low < lvl)]
            if len(hit):
                o = float(hit.Open.iloc[0])
                entry = (hit.index[0], max(lvl, o) if side > 0 else min(lvl, o), j); break
            j += 1
        if entry is None or days[j] < start or days[j] > end:
            i = max(j, i + 1); continue
        et, ep, j = entry
        out, k = None, j
        while k < len(days):
            g = by_day[days[k]]
            g = g[g.index >= et] if k == j else g
            st = g[(g.Low <= stop) if side > 0 else (g.High >= stop)]
            if len(st):
                o = float(st.Open.iloc[0])
                out = (st.index[0], 'stop (signal candle)', stop if st.index[0] == et else (min(stop, o) if side > 0 else max(stop, o))); break
            flip = line.iloc[k] < 0 if side > 0 else line.iloc[k] > 0
            if flip and k + 1 < len(days):
                out = (by_day[days[k + 1]].index[0], f'MACD crossed {"below" if side > 0 else "above"} 0', None); break
            k += 1
        sched.append((et, side, 'entry', ep))
        if out:
            sched.append((out[0], 0, out[1]) + ((out[2],) if out[2] is not None else ()))
            i = k                                      # the exit's decision day can itself start the next regime
        else:
            break
    return fc.run_schedule(m1[m1.index.date >= start], sched, CHARGES, cfg.lot_mode, cfg.roll_time)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
