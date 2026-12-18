"""Double Donchian (38-bar outer entry, 6-bar inner exit) — NIFTY near-month futures, positional.

Rules (defaults in strategy.json):
    Bars  : BAR_MINUTES (15) bars of NIFTY_F1 from 09:15, continuous; outer = highest high / lowest low of the
            OUTER (38) bars before the current one, inner = the same over INNER (6).
    Entry : flat — the first trade above the outer high buys, below the outer low sells, at the level (or the
            minute's open on a gap); only a fresh break (the previous bar was not already beyond its own channel).
    Exit  : long — the first trade below the inner low; short — above the inner high. An exit can be followed by
            an opposite entry in the same bar. MODE positional: rolls via fut_common.run_schedule.

The source restarts the channels on each new contract; here they run on NIFTY_F1's continuous series.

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
import intra_options as io                    # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'double_donchian_intraday'
    outer: int = int(os.environ.get('OUTER', 38))
    inner: int = int(os.environ.get('INNER', 6))
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 15))
    mode: str = os.environ.get('MODE', 'positional')
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    last_entry: str = os.environ.get('LAST_ENTRY', '14:45')
    square_off: str = os.environ.get('SQUARE_OFF', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=10)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    oh, ol = ta.donchian(b, cfg.outer)
    ih, il = ta.donchian(b, cfg.inner)
    fresh_up = ~(b.Close.shift() > oh.shift())
    fresh_dn = ~(b.Close.shift() < ol.shift())
    sched, pos = [], 0
    for i in range(len(b)):
        if b.index[i].date() < start or not np.isfinite(oh.iloc[i]):
            continue
        w = m1[(m1.index >= b.index[i]) & (m1.index < b.close_ts.iloc[i])]
        for t, o, h, l in zip(w.index, w.Open, w.High, w.Low):
            if pos > 0 and l < il.iloc[i]:
                sched.append((t, 0, f'inner {cfg.inner}-bar low', min(il.iloc[i], o))); pos = 0
            elif pos < 0 and h > ih.iloc[i]:
                sched.append((t, 0, f'inner {cfg.inner}-bar high', max(ih.iloc[i], o))); pos = 0
            if pos == 0:
                if h > oh.iloc[i] and fresh_up.iloc[i]:
                    sched.append((t, 1, 'entry', max(oh.iloc[i], o))); pos = 1
                elif l < ol.iloc[i] and fresh_dn.iloc[i]:
                    sched.append((t, -1, 'entry', min(ol.iloc[i], o))); pos = -1
    return fc.run_schedule(m1[m1.index.date >= start], sched, CHARGES, cfg.lot_mode, cfg.roll_time)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
