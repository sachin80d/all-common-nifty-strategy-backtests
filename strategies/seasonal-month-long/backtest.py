"""Month-of-year seasonality: long NIFTY futures through each chosen month (September by default).

Rules (defaults in strategy.json; MONTH_MODE fixed, STRONG_MONTHS Sep): buy 1 lot of NIFTY_F1 at the last print of
the last session of the month before a picked month; sell at the last print of the picked month's last session ('month end'). Two picked
months in a row are two trades. The futures expiry inside the month closes the position at its last print ('expiry') and the rest is
carried in the next contract from the next session's first print (fut_common.hold_rolled; no next-month 1-min before Aug 2026); an entry
on an expiry day enters at the next session's first print. sell_in_may / walk_forward are not implemented.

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
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)

MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']


@dataclass
class Config:
    name: str = 'month_of_year_seasonality_long'
    month_mode: str = os.environ.get('MONTH_MODE', 'fixed')
    strong_months: str = os.environ.get('STRONG_MONTHS', 'Sep')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    assert cfg.month_mode == 'fixed'
    picked = {MONTHS.index(m.strip()[:3].title()) + 1 for m in cfg.strong_months.split(',')}
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=40)) & (m1.index.date <= end)]
    rolls = set(fc.f1_roll_days())
    days = sorted(set(m1.index.date))
    by_day = {k: g for k, g in m1.groupby(m1.index.date)}
    trades = []
    for ym in sorted({(d.year, d.month) for d in days}):
        if ym[1] not in picked:
            continue
        md = [d for d in days if (d.year, d.month) == ym]
        prev = [d for d in days if d < md[0]]
        if not prev or md[-1] < start or md[-1] > end or md[-1] == days[-1] and (md[-1] + datetime.timedelta(days=1)).month == ym[1]:
            continue
        e = prev[-1]
        if e in rolls:
            g = by_day[md[0]]
            et, ep = g.index[0], float(g.Open.iloc[0])
        else:
            g = by_day[e]
            et, ep = g.index[-1], float(g.Close.iloc[-1])
        trades += fc.hold_rolled(CHARGES, by_day, days, rolls, 1, et, ep, md[-1], 'month end', fc.lot(md[0], cfg.lot_mode))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
