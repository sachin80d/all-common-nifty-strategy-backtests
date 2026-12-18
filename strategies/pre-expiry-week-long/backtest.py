"""Expiry-week drift: long NIFTY futures from 4 sessions before the monthly expiry to the expiry close.

Rules (defaults in strategy.json; EXPIRY_TYPE monthly, EXIT_ON expiry, DIRECTION long): buy 1 lot of NIFTY_F1 at
the last print of the session DAYS_BEFORE_EXPIRY (4) sessions before the futures expiry session; sell at the expiry session's last print
('expiry-day close'; EXIT_ON before: the session before). weekly expiries are not implemented.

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
    name: str = 'expiry_week_drift_long'
    days_before_expiry: int = int(os.environ.get('DAYS_BEFORE_EXPIRY', 4))
    expiry_type: str = os.environ.get('EXPIRY_TYPE', 'monthly')
    exit_on: str = os.environ.get('EXIT_ON', 'expiry')
    direction: str = os.environ.get('DIRECTION', 'long')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    assert cfg.expiry_type == 'monthly'
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=15)) & (m1.index.date <= end)]
    days = sorted(set(m1.index.date))
    by_day = {k: g for k, g in m1.groupby(m1.index.date)}
    side = 1 if cfg.direction == 'long' else -1
    trades = []
    for r in sorted(fc.f1_roll_days()):
        if r not in days:
            continue
        k = days.index(r)
        if k < cfg.days_before_expiry:
            continue
        e, x = days[k - cfg.days_before_expiry], (r if cfg.exit_on == 'expiry' else days[k - 1])
        if not (start <= e <= end):
            continue
        ge, gx = by_day[e], by_day[x]
        trades.append(fc.trade_row(CHARGES, ge.index[-1], gx.index[-1], side, float(ge.Close.iloc[-1]), float(gx.Close.iloc[-1]),
                                   'expiry-day close' if cfg.exit_on == 'expiry' else 'day before expiry', fc.lot(e, cfg.lot_mode)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
