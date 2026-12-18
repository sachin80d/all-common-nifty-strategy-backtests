"""Day-of-week tilt: long NIFTY futures over Wednesday, close to close.

Rules (defaults in strategy.json; TARGET_WEEKDAY Wednesday, DIRECTION long, RETURN_WINDOW close_to_close): buy 1
lot of NIFTY_F1 at the last print of the session before each Wednesday session; sell at the Wednesday session's last print. When the entry
session is the futures expiry day the next month would be needed (NIFTY_F2 1-min exists only from Aug 2026), so — as the source does without
the next contract — the entry falls back to Wednesday's first print ("after roll"). open_to_close enters at Wednesday's first print.
(weekend_close_to_open is not implemented.) Each trade is tagged "<weekday>, <n> to expiry".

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

import intra_options as io                    # noqa: E402

WD = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']


@dataclass
class Config:
    name: str = 'day_of_week_futures_tilt'
    target_weekday: str = os.environ.get('TARGET_WEEKDAY', 'Wednesday')
    direction: str = os.environ.get('DIRECTION', 'long')
    return_window: str = os.environ.get('RETURN_WINDOW', 'close_to_close')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    assert cfg.return_window in ('close_to_close', 'open_to_close')
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=7)) & (m1.index.date <= end)]
    rolls = set(fc.f1_roll_days())
    side = 1 if cfg.direction == 'long' else -1
    days = sorted(set(m1.index.date))
    by_day = {k: g for k, g in m1.groupby(m1.index.date)}
    wd = WD.index(cfg.target_weekday)
    expiries = sorted({io.last_session(l) or l for v in io.lx().values() for l in v})
    trades = []
    for k, d in enumerate(days):
        if d < start or d.weekday() != wd or k == 0:
            continue
        g, pg = by_day[d], by_day[days[k - 1]]
        if cfg.return_window == 'close_to_close' and days[k - 1] not in rolls:
            et, ep, tag = pg.index[-1], float(pg.Close.iloc[-1]), ''
        else:
            et, ep, tag = g.index[0], float(g.Open.iloc[0]), ' (after roll)' if cfg.return_window == 'close_to_close' else ''
        nx = next((e for e in expiries if e >= d), None)
        n = sum(1 for x in days if d < x <= nx) if nx else -1
        trades.append(fc.trade_row(CHARGES, et, g.index[-1], side, ep, float(g.Close.iloc[-1]), 'weekday close' + tag,
                                   fc.lot(d, cfg.lot_mode), tag=f'{cfg.target_weekday}, {n} to expiry'))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
