"""Year-end drift: long NIFTY futures over the year's last SESSIONS (4) sessions.

Rules (defaults in strategy.json): buy 1 lot of NIFTY_F1 at the last print of the session SESSIONS (4) sessions
before the calendar year's last trading session; sell at the year's last session's last print ('year-end close'). EXIT_SHIFT_DAYS > 0 holds
that many sessions into January. Roll: if a futures expiry falls inside the hold the position closes at that session's last print
('expiry') and re-opens in the next month at the next session's first print (NIFTY_F2 1-min exists only from Aug 2026); an entry on the
expiry day itself enters at the next session's first print.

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
    name: str = 'year_end_last_sessions_long'
    sessions: int = int(os.environ.get('SESSIONS', 4))
    exit_shift_days: int = int(os.environ.get('EXIT_SHIFT_DAYS', 0))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start) & (m1.index.date <= end + datetime.timedelta(days=40))]
    rolls = set(fc.f1_roll_days())
    days = sorted(set(m1.index.date))
    by_day = {k: g for k, g in m1.groupby(m1.index.date)}
    trades = []
    for y in sorted({d.year for d in days}):
        yd = [d for d in days if d.year == y]
        if not yd or yd[-1].month != 12 or yd[-1].day < 24:
            continue
        j = days.index(yd[-1])
        e, x = days[j - cfg.sessions], days[min(j + cfg.exit_shift_days, len(days) - 1)]
        if not (start <= e <= end):
            continue
        g = by_day[e]
        if e in rolls:
            nx = days[days.index(e) + 1]
            et, ep = by_day[nx].index[0], float(by_day[nx].Open.iloc[0])
        else:
            et, ep = g.index[-1], float(g.Close.iloc[-1])
        for r in sorted(r for r in rolls if et.date() <= r < x):
            gr = by_day[r]
            if gr.index[-1] > et:
                trades.append(fc.trade_row(CHARGES, et, gr.index[-1], 1, ep, float(gr.Close.iloc[-1]), 'expiry', fc.lot(e, cfg.lot_mode)))
            nx = days[days.index(r) + 1]
            et, ep = by_day[nx].index[0], float(by_day[nx].Open.iloc[0])
        gx = by_day[x]
        trades.append(fc.trade_row(CHARGES, et, gx.index[-1], 1, ep, float(gx.Close.iloc[-1]), 'year-end close', fc.lot(e, cfg.lot_mode)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
