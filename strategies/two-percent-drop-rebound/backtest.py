"""Rebound after a large down day — NIFTY near-month futures, long, 5 sessions.

Rules (defaults in strategy.json):
    Event : a session whose close-to-close return of the rolled future (back-adjusted daily closes) is ≤ DROP_PCT (−2) %;
            later events are ignored for COOLDOWN_SESSIONS (10) sessions.
    Entry : 1 near-month future at ENTRY_TIME (09:16) the next session.
    Exit  : the close of the HOLD_SESSIONS (5)-th session counting the entry session. No stop / target.
    Roll  : fut_common.run_schedule (expiry day closed at ROLL_TIME 15:15, reopened the next session).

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
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'post_large_down_day_rebound'
    drop_pct: float = float(os.environ.get('DROP_PCT', -2.0))
    hold_sessions: int = int(os.environ.get('HOLD_SESSIONS', 5))
    cooldown_sessions: int = int(os.environ.get('COOLDOWN_SESSIONS', 10))
    entry_time: str = os.environ.get('ENTRY_TIME', '09:16')
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    adj, _ = fc.load_adjusted()
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start) & (m1.index.date <= end + datetime.timedelta(days=15))]
    dc = adj.groupby(adj.index.date).Close.last()
    ret = (dc / dc.shift() - 1) * 100
    last = m1.groupby(m1.index.date).apply(lambda g: (g.index[-1], float(g.Close.iloc[-1])))
    days = list(last.index)
    sched, cool = [], -1
    for k, d in enumerate(days):
        if d > end or k + cfg.hold_sessions >= len(days):
            break
        if k <= cool or not ret.get(d, 0) <= cfg.drop_pct:
            continue
        cool = k + cfg.cooldown_sessions
        e_day, x_day = days[k + 1], days[k + cfg.hold_sessions]
        sched.append((pd.Timestamp(f'{e_day} {cfg.entry_time}'), 1, 'entry'))
        sched.append((last[x_day][0], 0, f'{cfg.hold_sessions}-session exit', last[x_day][1]))
    return fc.run_schedule(m1, sched, CHARGES, cfg.lot_mode, cfg.roll_time)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
