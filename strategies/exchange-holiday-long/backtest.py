"""Holiday effect: long NIFTY futures across an exchange holiday (VARIANT post_holiday).

Rules (defaults in strategy.json): holidays are weekdays with no session between two consecutive NIFTY_F1 sessions;
a run of more than MAX_HOLIDAY_WEEKDAYS (2) is a data gap. post_holiday: buy 1 lot at the last print of the session right before a holiday,
sell at the last print of the first session after it. pre_holiday: buy at the last print of the session before that one, sell at the
pre-holiday session's last print. When the entry session is the futures expiry day the next month would be needed (no NIFTY_F2 1-min
before Aug 2026), so that holiday is skipped. new_year is not implemented.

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
    name: str = 'holiday_effect_pre_post'
    variant: str = os.environ.get('VARIANT', 'post_holiday')
    max_holiday_weekdays: int = int(os.environ.get('MAX_HOLIDAY_WEEKDAYS', 2))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    assert cfg.variant in ('post_holiday', 'pre_holiday')
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=10)) & (m1.index.date <= end + datetime.timedelta(days=10))]
    rolls = set(fc.f1_roll_days())
    days = sorted(set(m1.index.date))
    by_day = {k: g for k, g in m1.groupby(m1.index.date)}
    trades = []
    for k in range(1, len(days) - 1):
        a, b_ = days[k], days[k + 1]
        gap = [a + datetime.timedelta(days=i) for i in range(1, (b_ - a).days)]
        wk = [x for x in gap if x.weekday() < 5]
        if not wk or len(wk) > cfg.max_holiday_weekdays:
            continue
        if cfg.variant == 'post_holiday':
            e, x = a, b_
        else:
            e, x = days[k - 1], a
        if not (start <= e <= end) or e in rolls:
            continue
        ge, gx = by_day[e], by_day[x]
        trades.append(fc.trade_row(CHARGES, ge.index[-1], gx.index[-1], 1, float(ge.Close.iloc[-1]), float(gx.Close.iloc[-1]),
                                   'close of held session', fc.lot(e, cfg.lot_mode), holiday=str(wk[0])))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
