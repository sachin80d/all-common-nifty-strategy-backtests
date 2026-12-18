"""Second 15-minute candle breakout on the VWAP side — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json):
    Candle: CANDLE_FROM..CANDLE_TO (09:30-09:45) of NIFTY_F1; VWAP = the session VWAP at its last minute.
    Entry : candle closed above the VWAP → buy at the first trade above its high + TICK_SIZE (0.1); below → sell
            below its low − 0.1. The order rests 09:45..LAST_ENTRY (15:00); one trade a day.
    Stop  : long — candle low − 0.1; short — candle high + 0.1. Exit: stop or SQUARE_OFF 15:15. No target.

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
    name: str = 'second_15m_candle_vwap_breakout'
    candle_from: str = os.environ.get('CANDLE_FROM', '09:30')
    candle_to: str = os.environ.get('CANDLE_TO', '09:45')
    tick_size: float = float(os.environ.get('TICK_SIZE', 0.1))
    last_entry: str = os.environ.get('LAST_ENTRY', '15:00')
    square_off: str = os.environ.get('SQUARE_OFF', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start) & (m1.index.date <= end)]
    vw = ta.vwap(m1)
    trades = []
    for d, g in m1.groupby(m1.index.date):
        a, z = pd.Timestamp(f'{d} {cfg.candle_from}'), pd.Timestamp(f'{d} {cfg.candle_to}')
        c = g[(g.index >= a) & (g.index < z)]
        if c.empty:
            continue
        v = vw[vw.index < z]
        if v.empty:
            continue
        hi, lo, cl = c.High.max() + cfg.tick_size, c.Low.min() - cfg.tick_size, float(c.Close.iloc[-1])
        side = 1 if cl > v.iloc[-1] else -1 if cl < v.iloc[-1] else 0
        if not side:
            continue
        lvl, stop = (hi, lo) if side > 0 else (lo, hi)
        w = g[(g.index >= z) & (g.index <= pd.Timestamp(f'{d} {cfg.last_entry}'))]
        hit = w[(w.High >= lvl) if side > 0 else (w.Low <= lvl)]
        if hit.empty:
            continue
        o = float(hit.Open.iloc[0])
        ep, et = (max(lvl, o) if side > 0 else min(lvl, o)), hit.index[0]
        xt, xp, why = fc.exit_scan(g, et, side, stop, None, pd.Timestamp(f'{d} {cfg.square_off}'), 'candle stop', '', f'time {cfg.square_off}')
        trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode)))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
