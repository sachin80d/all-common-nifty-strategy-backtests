"""Dual Thrust — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json):
    Range : over the previous N_DAYS (5) sessions of NIFTY_F1 daily bars, HH / LL = highest high /
            lowest low, HC / LC = highest / lowest close; range = max(HH − LC, HC − LL).
    Levels: upper = today's open + K1 × range, lower = open − K2 × range.
    Trade : first trade above upper → buy 1; below lower → sell 1 (filled at the level, or the
            minute's open if it opened through it). The opposite level then reverses the position
            once (one entry per side per day). Square off at EXIT_TIME (15:15).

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
    name: str = 'dual_thrust_intraday'
    n_days: int = int(os.environ.get('N_DAYS', 5))
    k1: float = float(os.environ.get('K1', 0.5))
    k2: float = float(os.environ.get('K2', 0.5))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=20)) & (m1.index.date <= end)]
    d = ta.daily(m1)
    rng = pd.concat([d.High.rolling(cfg.n_days).max() - d.Close.rolling(cfg.n_days).min(),
                     d.Close.rolling(cfg.n_days).max() - d.Low.rolling(cfg.n_days).min()], axis=1).max(axis=1).shift()
    rng.index = rng.index.date
    t_x = datetime.time.fromisoformat(cfg.exit_time)
    trades = []
    for day, g in m1[m1.index.date >= start].groupby(m1[m1.index.date >= start].index.date):
        r = rng.get(day)
        if r is None or not r == r:
            continue
        o0 = float(g.Open.iloc[0])
        up, lo = o0 + cfg.k1 * r, o0 - cfg.k2 * r
        qty = fc.lot(day, cfg.lot_mode)
        pos, used = None, set()
        for ts, o, h, l in zip(g.index, g.Open, g.High, g.Low):
            if ts.time() >= t_x:
                break
            for side, hit, lvl in ((1, h > up, up), (-1, l < lo, lo)):
                if not hit or side in used or (pos and pos[0] == side):
                    continue
                px = max(lvl, o) if side > 0 else min(lvl, o)
                if pos:
                    trades.append(fc.trade_row(CHARGES, pos[1], ts, pos[0], pos[2], px, 'reverse', qty))
                pos = (side, ts, px)
                used.add(side)
        if pos:
            x = g[g.index.time >= t_x]
            xp, xt = (float(x.Open.iloc[0]), x.index[0]) if len(x) else (float(g.Close.iloc[-1]), g.index[-1])
            trades.append(fc.trade_row(CHARGES, pos[1], xt, pos[0], pos[2], xp, f'time {cfg.exit_time}', qty))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
