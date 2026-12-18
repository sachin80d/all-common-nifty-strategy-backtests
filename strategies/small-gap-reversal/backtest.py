"""Gap-fill fade — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json):
    Gap   : session open vs previous close (NIFTY_F1); trade only if MIN_GAP_PCT (0.2) ≤ |gap| ≤ MAX_GAP_PCT (0.5) %.
    Confirm: the first CONFIRM_BAR_MIN (15) minutes form the opening bar; gap up and it closes below the open
            → sell at the next trade; gap down and it closes above → buy.
    Stop  : the opening bar's high (short) / low (long). Target: the previous close. EXIT_TIME 15:15.
            No trade if the entry price is already at the target or stop.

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
    name: str = 'gap_fill_fade'
    min_gap_pct: float = float(os.environ.get('MIN_GAP_PCT', 0.2))
    max_gap_pct: float = float(os.environ.get('MAX_GAP_PCT', 0.5))
    confirm_bar_min: int = int(os.environ.get('CONFIRM_BAR_MIN', 15))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=7)) & (m1.index.date <= end)]
    pc = m1.groupby(m1.index.date).Close.last().shift()
    trades = []
    for d, g in m1[m1.index.date >= start].groupby(m1[m1.index.date >= start].index.date):
        p = pc.get(d)
        if p is None or not p == p:
            continue
        o = float(g.Open.iloc[0])
        gap = (o - p) / p * 100
        if not cfg.min_gap_pct <= abs(gap) <= cfg.max_gap_pct:
            continue
        tc = pd.Timestamp(f'{d} 09:15') + pd.Timedelta(minutes=cfg.confirm_bar_min)
        ob = g[g.index < tc]
        c = float(ob.Close.iloc[-1])
        if gap > 0 and c < o:
            side, stop = -1, ob.High.max()
        elif gap < 0 and c > o:
            side, stop = 1, ob.Low.min()
        else:
            continue
        ep, et = fc.price_at(g, tc)
        if ep is None or (ep - stop) * side <= 0 or (p - ep) * side <= 0:
            continue
        xt, xp, why = fc.exit_scan(g, et, side, stop, p, pd.Timestamp(f'{d} {cfg.exit_time}'), 'stop (opening bar)', 'gap filled', f'time {cfg.exit_time}')
        trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
