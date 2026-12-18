"""Intraday session fade: short the open, cover the close — NIFTY near-month futures.

Rules (defaults in strategy.json): every trading day sell 1 lot of NIFTY_F1 at ENTRY_TIME (09:16; the open of that
minute) and buy it back at EXIT_TIME (15:20). No stop, no target.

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
    name: str = 'nifty_futures_intraday_session_fade'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:16')
    exit_time: str = os.environ.get('EXIT_TIME', '15:20')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start) & (m1.index.date <= end)]
    trades = []
    for d, g in m1.groupby(m1.index.date):
        ep, et = fc.price_at(g, pd.Timestamp(f'{d} {cfg.entry_time}'))
        if ep is None:
            continue
        xt, xp, why = fc.exit_scan(g, et, -1, None, None, pd.Timestamp(f'{d} {cfg.exit_time}'), time_why=f'cover {cfg.exit_time}')
        trades.append(fc.trade_row(CHARGES, et, xt, -1, ep, xp, why, fc.lot(d, cfg.lot_mode)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
