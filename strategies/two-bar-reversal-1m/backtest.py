"""1-min two-candle engulfing reversal with an SMA(5) filter — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json): 1-min bars of NIFTY_F1 per session; MA = SMA(MA_LEN 5) of closes. On a bar closing
ENTRY_FROM..ENTRY_TO (09:20..15:00), at the next print: SELL when the previous bar rose and this one fell with its high below the previous
close, its close below the previous open, its low below the previous low and MA > this close; BUY on the mirror with MA < this close. Stop:
above the highest high of the last three bars (this and the two before) for a short, below their lowest low for a long (the level, or the
worse open). EXIT_TIME 15:15. One at a time, ≤ MAX_TRADES_PER_DAY (4).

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
    name: str = 'two_candle_engulf_reversal_ma_filter_1m'
    ma_len: int = int(os.environ.get('MA_LEN', 5))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:20')
    entry_to: str = os.environ.get('ENTRY_TO', '15:00')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    max_trades_per_day: int = int(os.environ.get('MAX_TRADES_PER_DAY', 4))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start) & (m1.index.date <= end)]
    trades = []
    for d, g in m1.groupby(m1.index.date):
        o, h, l, c = g.Open.values, g.High.values, g.Low.values, g.Close.values
        ma = g.Close.rolling(cfg.ma_len).mean().values
        idx = g.index
        lo, hi, t_end = pd.Timestamp(f'{d} {cfg.entry_from}'), pd.Timestamp(f'{d} {cfg.entry_to}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        free, n = None, 0
        for i in range(2, len(g)):
            ct = idx[i] + pd.Timedelta(minutes=1)
            if not (lo <= ct <= hi) or n >= cfg.max_trades_per_day or (free and ct < free) or not np.isfinite(ma[i]):
                continue
            side = 0
            if c[i - 1] > o[i - 1] and c[i] < o[i] and h[i] < c[i - 1] and c[i] < o[i - 1] and l[i] < l[i - 1] and ma[i] > c[i]:
                side = -1
            elif c[i - 1] < o[i - 1] and c[i] > o[i] and l[i] > c[i - 1] and c[i] > o[i - 1] and h[i] > h[i - 1] and ma[i] < c[i]:
                side = 1
            if not side:
                continue
            ep, et = fc.price_at(g, ct)
            if ep is None:
                continue
            stop = l[i - 2:i + 1].min() if side > 0 else h[i - 2:i + 1].max()
            xt, xp, why = fc.exit_scan(g, et, side, stop, None, t_end, 'stop (3-bar extreme)', None, 'time 15:15')
            trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode)))
            n += 1
            free = xt + pd.Timedelta(seconds=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
