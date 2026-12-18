"""Daily RSI crossing its own EMA, ATR stop — NIFTY near-month futures, long only, positional.

Rules (defaults in strategy.json): daily bars of the rolled near-month future (back-adjusted, so the stop moves by
the roll jump); Wilder RSI(RSI_PERIOD 14), smoothed line = EMA(SMOOTHING 9) of the RSI, Wilder ATR(ATR_PERIOD 14). A close where the RSI
crosses above the line buys LOTS (2) at the next session's first trade; stop = signal close − ATR_MULT (2.5) × ATR, fixed, at market once
crossed (stop level or the worse open); a close where the RSI crosses below the line sells at the next session's first trade. Re-entry on
the next positive cross. On the futures expiry day the long closes at ROLL_TIME (15:15) and is re-bought at the next session's first trade
(fut_common.run_schedule on raw NIFTY_F1).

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
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'smoothed_rsi_crossover_eod'
    rsi_period: int = int(os.environ.get('RSI_PERIOD', 14))
    smoothing: int = int(os.environ.get('SMOOTHING', 9))
    atr_period: int = int(os.environ.get('ATR_PERIOD', 14))
    atr_mult: float = float(os.environ.get('ATR_MULT', 2.5))
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    lots: int = int(os.environ.get('LOTS', 2))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    adj, _ = fc.load_adjusted()
    raw = fc.load('NIFTY_F1')
    lo_d = start - datetime.timedelta(days=200)
    adj = adj[(adj.index.date >= lo_d) & (adj.index.date <= end)]
    raw = raw[(raw.index.date >= lo_d) & (raw.index.date <= end)]
    d = ta.daily(adj)
    r = ta.rsi(d.Close, cfg.rsi_period)
    s = ta.ema(r.dropna(), cfg.smoothing).reindex(r.index)
    a = ta.atr(d, cfg.atr_period)
    days = list(d.index.date)
    by_day = {k: g for k, g in adj.groupby(adj.index.date)}
    off = (adj.Open - raw.Open.reindex(adj.index))
    sched, pos, stop = [], 0, None
    for i in range(1, len(d) - 1):
        nxt = days[i + 1]
        if pos and days[i] >= start:                          # stop during session i
            g = by_day[days[i]]
            g = g[g.index >= pos_ts]
            hit = g[g.Low <= stop]
            if len(hit):
                t = hit.index[0]
                sched.append((t, 0, 'ATR stop', min(stop, float(hit.Open.iloc[0])) - off[t]))
                pos = 0
        if days[i] < start or not np.isfinite(s.iloc[i - 1]):
            continue
        up = r.iloc[i] > s.iloc[i] and r.iloc[i - 1] <= s.iloc[i - 1]
        dn = r.iloc[i] < s.iloc[i] and r.iloc[i - 1] >= s.iloc[i - 1]
        t0 = by_day[nxt].index[0]
        if pos and dn:
            sched.append((t0, 0, 'RSI crossed below its EMA')); pos = 0
        elif not pos and up:
            sched.append((t0, cfg.lots, 'entry')); pos, stop, pos_ts = 1, d.Close.iloc[i] - cfg.atr_mult * a.iloc[i], t0
    return fc.run_schedule(raw[raw.index.date >= start], sched, CHARGES, cfg.lot_mode, cfg.roll_time)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
