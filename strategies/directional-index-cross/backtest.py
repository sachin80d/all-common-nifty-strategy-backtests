"""ADX / DI crossover with ADX ≥ 25, signal-candle stop and a prior-day trail — NIFTY near-month futures, positional.

Rules (defaults in strategy.json): daily bars of the back-adjusted rolled future; Wilder ADX / +DI / −DI
(ADX_PERIOD 14). A close where +DI crosses above −DI with ADX ≥ ADX_MIN (25) → buy at the next session's first trade; −DI above +DI →
sell; one trade at a time. Stop: the signal candle's low (long) / high (short). TRAIL: once a daily close is 1R in favour, the stop moves
each session to the previous day's low (high), never loosening. Held through rolls (fut_common.run_schedule carry=True).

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
    name: str = 'adx_di_crossover_25'
    adx_period: int = int(os.environ.get('ADX_PERIOD', 14))
    adx_min: float = float(os.environ.get('ADX_MIN', 25.0))
    trail: bool = os.environ.get('TRAIL', '1') != '0'
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1, _ = fc.load_adjusted()
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=120)) & (m1.index.date <= end)]
    d = ta.daily(m1)
    adx, pdi, ndi = ta.adx(d, cfg.adx_period)
    days = list(d.index.date)
    by_day = {k: g for k, g in m1.groupby(m1.index.date)}
    sched, i = [], 1
    while i < len(d) - 1:
        t = days[i]
        up = pdi.iloc[i] > ndi.iloc[i] and pdi.iloc[i - 1] <= ndi.iloc[i - 1] and adx.iloc[i] >= cfg.adx_min
        dn = ndi.iloc[i] > pdi.iloc[i] and ndi.iloc[i - 1] <= pdi.iloc[i - 1] and adx.iloc[i] >= cfg.adx_min
        if t < start or not (up or dn):
            i += 1; continue
        side = 1 if up else -1
        g = by_day[days[i + 1]]
        et, ep = g.index[0], float(g.Open.iloc[0])
        stop = d.Low.iloc[i] if side > 0 else d.High.iloc[i]
        R = abs(ep - stop)
        sched.append((et, side, 'entry'))
        out, j = None, i + 1
        while j < len(d):
            gg = by_day[days[j]]
            gg = gg[gg.index >= et] if j == i + 1 else gg
            hit = gg[(gg.Low <= stop) if side > 0 else (gg.High >= stop)]
            if len(hit):
                o = float(hit.Open.iloc[0])
                out = (hit.index[0], min(stop, o) if side > 0 else max(stop, o)); break
            if cfg.trail and (d.Close.iloc[j] - ep) * side >= R:
                new = d.Low.iloc[j] if side > 0 else d.High.iloc[j]
                stop = max(stop, new) if side > 0 else min(stop, new)
            j += 1
        if out is None:
            break
        sched.append((out[0], 0, 'leg stop (signal candle / trail)', out[1]))
        i = j
    return fc.run_schedule(m1[m1.index.date >= start], sched, CHARGES, cfg.lot_mode, carry=True)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
