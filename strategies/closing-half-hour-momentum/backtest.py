"""Last half-hour intraday momentum — NIFTY near-month futures.

Rules (defaults in strategy.json):
    Signal: r1 = NIFTY_F1 at FIRST_WINDOW_END (09:45) / previous session's close − 1.
    Entry : LAST_WINDOW_MIN (30) minutes before the session's close (15:00): buy if r1 > MIN_ABS_R1_PCT (0) %,
            sell if below −0 %.
    Exit  : EXIT_BEFORE_CLOSE_MIN (2) minutes before the close (15:28). No stop / target.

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
    name: str = 'last_half_hour_intraday_momentum'
    first_window_end: str = os.environ.get('FIRST_WINDOW_END', '09:45')
    last_window_min: int = int(os.environ.get('LAST_WINDOW_MIN', 30))
    exit_before_close_min: int = int(os.environ.get('EXIT_BEFORE_CLOSE_MIN', 2))
    min_abs_r1_pct: float = float(os.environ.get('MIN_ABS_R1_PCT', 0.0))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=7)) & (m1.index.date <= end)]
    pc = m1.groupby(m1.index.date).Close.last().shift()
    trades = []
    for d, g in m1[m1.index.date >= start].groupby(m1[m1.index.date >= start].index.date):
        p = pc.get(d)
        f, _ = fc.price_at(g, pd.Timestamp(f'{d} {cfg.first_window_end}'))
        close_ts = g.index[-1] + pd.Timedelta(minutes=1)
        if p is None or f is None or close_ts.time() < datetime.time(15, 0):
            continue
        r1 = (f / p - 1) * 100
        side = 1 if r1 > cfg.min_abs_r1_pct else -1 if r1 < -cfg.min_abs_r1_pct else 0
        if not side:
            continue
        ep, et = fc.price_at(g, close_ts - pd.Timedelta(minutes=cfg.last_window_min))
        xp, xt = fc.price_at(g, close_ts - pd.Timedelta(minutes=cfg.exit_before_close_min))
        if ep is None or xp is None:
            continue
        trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, 'last half hour', fc.lot(d, cfg.lot_mode)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
