"""Supertrend multi-timeframe (125-min signal, daily filter) — NIFTY near-month futures, long only.

Rules (defaults in strategy.json):
    Bars  : BAR_MINUTES (125) bars of NIFTY_F1 anchored at 09:15 (three a session, the last to the
            close), and daily bars; Supertrend(ATR_PERIOD 14, MULTIPLIER 2) on both (ta.supertrend).
    Filter: the daily Supertrend of the last completed session before the signal bar is green.
    Signal: a 125-min bar closes with its Supertrend turning red → green (the signal candle).
    Entry : buy at the first trade above the signal candle's high within the next ENTRY_WINDOW_BARS
            (3) bars (a buy-stop; a gap above it fills at the gap price); not if the line turns red first.
    Stop  : the signal candle's low (fill at it, or the worse open).
    Exit  : a 125-min bar closes turning red → sell at the next trade. Roll: fut_common.run_schedule.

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
    name: str = 'supertrend_multi_timeframe_filter'
    atr_period: int = int(os.environ.get('ATR_PERIOD', 14))
    multiplier: float = float(os.environ.get('MULTIPLIER', 2.0))
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 125))
    entry_window_bars: int = int(os.environ.get('ENTRY_WINDOW_BARS', 3))
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=80)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    b['dir'], _ = ta.supertrend(b, cfg.atr_period, cfg.multiplier)
    d = ta.daily(m1)
    ddir, _ = ta.supertrend(d, cfg.atr_period, cfg.multiplier)
    ddir.index = ddir.index.date
    sched, i, n = [], 1, len(b)
    while i < n:
        if b.index[i].date() < start or not (b.dir.iloc[i] > 0 and b.dir.iloc[i - 1] < 0):
            i += 1; continue
        prev = ddir[ddir.index < b.index[i].date()]
        if prev.empty or prev.iloc[-1] <= 0:
            i += 1; continue
        hi, lo = b.High.iloc[i], b.Low.iloc[i]
        entry = None
        for j in range(i + 1, min(i + 1 + cfg.entry_window_bars, n)):
            w = m1[(m1.index >= b.index[j]) & (m1.index < b.close_ts.iloc[j])]
            hit = w[w.High > hi]
            if len(hit):
                entry = (hit.index[0], max(hi, float(hit.Open.iloc[0]))); break
            if b.dir.iloc[j] < 0:
                break
        if entry is None:
            i += 1; continue
        sched.append((entry[0], 1, 'entry', entry[1]))
        k = j
        out = None
        while k < n:
            w = m1[(m1.index >= (entry[0] if k == j else b.index[k])) & (m1.index < b.close_ts.iloc[k])]
            st = w[w.Low <= lo]
            if len(st):
                out = (st.index[0], 'stop (signal low)', min(lo, float(st.Open.iloc[0]))); break
            if b.dir.iloc[k] < 0:
                out = (b.close_ts.iloc[k], 'supertrend red', None); break
            k += 1
        if out is None:
            break
        sched.append((out[0], 0, out[1]) + ((out[2],) if out[2] is not None else ()))
        i = k + 1
    return fc.run_schedule(m1[m1.index.date >= start], sched, CHARGES, cfg.lot_mode, cfg.roll_time)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
