"""India VIX below 10 (a fresh complacency reading) → long NIFTY futures for 63 sessions.

Rules (defaults in strategy.json; VIX_MODE absolute): India VIX closes below VIX_LEVEL (10), and it is the first
such close after at least MIN_GAP_SESSIONS (42) sessions with none (VIX_MODE rank: the close at or below the RANK_PCT (15) percentile of
the last 252 closes). Buy 1 lot of NIFTY_F1 at the next session's first print; exit at the close of the HOLD_DAYS (63)-th session after
the signal. A signal while holding is ignored. A futures expiry inside the hold closes at its close ('expiry') and the rest is carried in
the next month from the next session's first print (fut_common.hold_rolled).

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
    name: str = 'low_vix_sub10_medium_term_long'
    vix_mode: str = os.environ.get('VIX_MODE', 'absolute')
    vix_level: float = float(os.environ.get('VIX_LEVEL', 10.0))
    rank_pct: float = float(os.environ.get('RANK_PCT', 15.0))
    min_gap_sessions: int = int(os.environ.get('MIN_GAP_SESSIONS', 42))
    hold_days: int = int(os.environ.get('HOLD_DAYS', 63))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    vix = fc.load('INDIAVIX')
    vc = vix.groupby(vix.index.date).Close.last()
    if cfg.vix_mode == 'rank':
        hit = vc <= vc.rolling(252).quantile(cfg.rank_pct / 100)
    else:
        hit = vc < cfg.vix_level
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start) & (m1.index.date <= end + datetime.timedelta(days=120))]
    rolls = set(fc.f1_roll_days())
    days = sorted(set(m1.index.date))
    by_day = {k: g for k, g in m1.groupby(m1.index.date)}
    vdays = list(vc.index)
    trades, free, last_hit = [], start, None
    for i, d in enumerate(vdays):
        if not hit.iloc[i]:
            continue
        fresh = last_hit is None or i - last_hit > cfg.min_gap_sessions
        last_hit = i
        if not fresh or d < max(start, free) or d > end or d not in days:
            continue
        k = days.index(d)
        if k + cfg.hold_days >= len(days):
            print(f'  {d}: signal, hold runs past the data'); continue
        e, x = days[k + 1], days[k + cfg.hold_days]
        g = by_day[e]
        trades += fc.hold_rolled(CHARGES, by_day, days, rolls, 1, g.index[0], float(g.Open.iloc[0]), x,
                                 f'held {cfg.hold_days} sessions', fc.lot(e, cfg.lot_mode))
        free = x + datetime.timedelta(days=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
