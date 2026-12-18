"""Gap beyond yesterday's high / low, fade after the first 15 minutes — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json): the session opens (NIFTY_F1's first bar) above yesterday's high → sell 1 at the
first trade after the first FIRST_BAR_MIN (15) minutes; below yesterday's low → buy. Stop SL_PCT (0.5) %, target TGT_PCT (1) % of entry
(fut_common.exit_scan); EXIT_TIME 15:15. One trade a day.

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
    name: str = 'pdh_pdl_gap_fade_first_15min'
    first_bar_min: int = int(os.environ.get('FIRST_BAR_MIN', 15))
    sl_pct: float = float(os.environ.get('SL_PCT', 0.5))
    tgt_pct: float = float(os.environ.get('TGT_PCT', 1.0))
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
        o = float(g.Open.iloc[0])
        side = -1 if o > prev.High.iloc[-1] else 1 if o < prev.Low.iloc[-1] else 0
        if not side:
            continue
        ep, et = fc.price_at(g, pd.Timestamp(f'{d} 09:15') + pd.Timedelta(minutes=cfg.first_bar_min))
        if ep is None:
            continue
        xt, xp, why = fc.exit_scan(g, et, side, ep * (1 - side * cfg.sl_pct / 100), ep * (1 + side * cfg.tgt_pct / 100),
                                   pd.Timestamp(f'{d} {cfg.exit_time}'), f'stop {cfg.sl_pct:g}%', f'target {cfg.tgt_pct:g}%', f'time {cfg.exit_time}')
        trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode)))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
