"""Heikin-Ashi contrarian (buy falling HA bars with no upper shadow) — NIFTY near-month futures, up to 3 units.

Rules (defaults in strategy.json):
    Candles: daily Heikin-Ashi of NIFTY_F1 (ta.heikin_ashi); "no upper shadow" = HA high within TOL_POINTS (0.05) of HA open,
            "no lower shadow" = HA low within 0.05 of HA open.
    Entry : a session closes with a falling HA candle with no upper shadow and a bigger body than the session before (also
            falling) → buy 1 at the next session's first trade; each further signal while long adds 1, ≤ MAX_UNITS (3).
    Exit  : a rising HA candle with no lower shadow after a rising HA candle → every unit sold at the next session's first trade.
    Roll  : fut_common.run_schedule (expiry day closed at ROLL_TIME 15:15, reopened next session); end: the window's last bar.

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
    name: str = 'heikin_ashi_pattern_contrarian'
    max_units: int = int(os.environ.get('MAX_UNITS', 3))
    tol_points: float = float(os.environ.get('TOL_POINTS', 0.05))
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=30)) & (m1.index.date <= end)]
    ha = ta.heikin_ashi(ta.daily(m1))
    first = m1.groupby(m1.index.date).apply(lambda g: g.index[0])
    days = list(first.index)
    fall = ha.Open > ha.Close
    body = (ha.Open - ha.Close).abs()
    no_up = (ha.High - ha.Open).abs() <= cfg.tol_points
    no_lo = (ha.Low - ha.Open).abs() <= cfg.tol_points
    sched, n = [], 0
    for i in range(1, len(ha)):
        d = ha.index[i].date()
        if d < start or days.index(d) + 1 >= len(days):
            continue
        nx = first[days[days.index(d) + 1]]
        if fall.iloc[i] and no_up.iloc[i] and fall.iloc[i - 1] and body.iloc[i] > body.iloc[i - 1] and n < cfg.max_units:
            n += 1
            sched.append((nx, n, 'entry'))
        elif n and not fall.iloc[i] and no_lo.iloc[i] and not fall.iloc[i - 1]:
            n = 0
            sched.append((nx, 0, '2 rising HA, no lower shadow'))
    return fc.run_schedule(m1[m1.index.date >= start], sched, CHARGES, cfg.lot_mode, cfg.roll_time)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
