"""Yesterday's range 61.8% retracement reclaim → long NIFTY futures to yesterday's high, intraday.

Rules (defaults in strategy.json): from yesterday's NIFTY_F1 high H and low L: entry level = H − LEVEL (0.618) ×
(H − L), stop = H − STOP_LEVEL (0.786) × (H − L), target = H. The first 1-min close ENTRY_FROM..ENTRY_TO (09:16..15:00) crossing up through
the entry level (the minute before closed at or below it) buys 1 lot at the next print; one trade a day. Stop / target at the level (or
the worse / better open); EXIT_TIME 15:15.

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
import pos_options as po                      # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'prior_range_fib_618_buy'
    level: float = float(os.environ.get('LEVEL', 0.618))
    stop_level: float = float(os.environ.get('STOP_LEVEL', 0.786))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:16')
    entry_to: str = os.environ.get('ENTRY_TO', '15:00')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=7)) & (m1.index.date <= end)]
    dd = ta.daily(m1)
    dd.index = dd.index.date
    trades = []
    for d, g in m1[m1.index.date >= start].groupby(m1[m1.index.date >= start].index.date):
        prev = dd[dd.index < d]
        if prev.empty:
            continue
        H, L = prev.High.iloc[-1], prev.Low.iloc[-1]
        lvl, stop = H - cfg.level * (H - L), H - cfg.stop_level * (H - L)
        c, idx = g.Close.values, g.index
        lo, hi = pd.Timestamp(f'{d} {cfg.entry_from}'), pd.Timestamp(f'{d} {cfg.entry_to}')
        for i in range(1, len(c)):
            ct = idx[i] + pd.Timedelta(minutes=1)
            if not (lo <= ct <= hi):
                continue
            if c[i - 1] <= lvl < c[i]:
                ep, et = fc.price_at(g, ct)
                if ep is None:
                    break
                xt, xp, why = fc.exit_scan(g, et, 1, stop, H, pd.Timestamp(f'{d} {cfg.exit_time}'), 'stop (fib 0.786)', 'target (prev high)', 'time 15:15')
                trades.append(fc.trade_row(CHARGES, et, xt, 1, ep, xp, why, fc.lot(d, cfg.lot_mode)))
                break
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
