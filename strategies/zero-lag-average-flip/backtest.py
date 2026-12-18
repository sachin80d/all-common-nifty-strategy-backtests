"""Ehlers zero-lag (error-correcting) EMA crossing the 69-bar EMA, always in — NIFTY near-month futures, positional.

Rules (defaults in strategy.json): BAR_MINUTES (15) session-anchored bars of the back-adjusted rolled future,
continuous (WARMUP_DAYS 20). EMA = LENGTH (69)-bar EMA of the close (alpha = 2 / 70); EC = alpha × (EMA + g × (close − previous EC)) +
(1 − alpha) × previous EC, with g chosen each bar from −GAIN_LIMIT/10 .. +GAIN_LIMIT/10 (22) in 0.1 steps to minimise |close − EC|. EC
crossing above EMA at a bar close → long at the next print; below → short; each cross reverses. STOP_POINTS 0 (off). On the futures
expiry day the side closes at ROLL_TIME (15:15) and re-opens at the next session's first print (fut_common.run_schedule on NIFTY_F1).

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
    name: str = 'zero_lag_ema_cross_15min'
    length: int = int(os.environ.get('LENGTH', 69))
    gain_limit: int = int(os.environ.get('GAIN_LIMIT', 22))
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 15))
    stop_points: float = float(os.environ.get('STOP_POINTS', 0))
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    warmup_days: int = int(os.environ.get('WARMUP_DAYS', 20))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    assert cfg.stop_points == 0
    adj, _ = fc.load_adjusted()
    adj = adj[(adj.index.date >= start - datetime.timedelta(days=cfg.warmup_days * 2)) & (adj.index.date <= end)]
    raw = fc.load('NIFTY_F1')
    raw = raw[(raw.index.date >= start) & (raw.index.date <= end)]
    b = fc.session_bars(adj, cfg.bar_minutes)
    c = b.Close.values
    a = 2 / (cfg.length + 1)
    ema = ta.ema(b.Close, cfg.length).values
    gains = np.arange(-cfg.gain_limit, cfg.gain_limit + 1) / 10
    ec = np.empty(len(c)); ec[0] = c[0]
    for i in range(1, len(c)):
        cand = a * (ema[i] + gains * (c[i] - ec[i - 1])) + (1 - a) * ec[i - 1]
        ec[i] = cand[np.argmin(np.abs(c[i] - cand))]
    above = ec > ema
    sched = [(b.close_ts.iloc[i], 1 if above[i] else -1, 'EC/EMA cross') for i in range(1, len(c))
             if above[i] != above[i - 1] and b.close_ts.iloc[i].date() >= start]
    return fc.run_schedule(raw, sched, CHARGES, cfg.lot_mode, cfg.roll_time)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
