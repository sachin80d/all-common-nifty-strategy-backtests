"""20-bar Donchian breakout on a volume surge, 1-ATR stop / 2R target — NIFTY near-month futures, intraday (DIRECTION long_only).

Rules (defaults in strategy.json): BAR_MINUTES (5) session-anchored bars of the back-adjusted rolled future,
continuous (WARMUP_DAYS 5); bar volume = the bar's summed 1-min traded quantity. A bar closing ENTRY_FROM..ENTRY_TO (09:30..14:45) with
close > the highest high of the previous N (20) bars and volume > VOL_MULT (1.5) × the previous 20 bars' average → buy at the next trade
(DIRECTION both also sells the mirror). R = STOP_ATR (1) × ATR(ATR_PERIOD 14) of the signal bar; stop R from the fill, target TARGET_R (2)
× R (fut_common.exit_scan); SQUARE_OFF 15:15. One trade at a time; re-entry on the next qualifying bar after the exit.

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
    name: str = 'nbar_donchian_breakout_volume_5m_index'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    n: int = int(os.environ.get('N', 20))
    vol_mult: float = float(os.environ.get('VOL_MULT', 1.5))
    atr_period: int = int(os.environ.get('ATR_PERIOD', 14))
    stop_atr: float = float(os.environ.get('STOP_ATR', 1.0))
    target_r: float = float(os.environ.get('TARGET_R', 2.0))
    direction: str = os.environ.get('DIRECTION', 'long_only')
    entry_from: str = os.environ.get('ENTRY_FROM', '09:30')
    entry_to: str = os.environ.get('ENTRY_TO', '14:45')
    square_off: str = os.environ.get('SQUARE_OFF', '15:15')
    warmup_days: int = int(os.environ.get('WARMUP_DAYS', 5))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1, _ = fc.load_adjusted()
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=cfg.warmup_days * 2 + 4)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    hh, ll = b.High.rolling(cfg.n).max().shift(), b.Low.rolling(cfg.n).min().shift()
    av = b.Volume.rolling(20).mean().shift()
    a = ta.atr(b, cfg.atr_period)
    vol_ok = (b.Volume > cfg.vol_mult * av) if cfg.vol_mult > 0 else pd.Series(True, index=b.index)
    trades = []
    for d, idx in b.groupby(b.index.date).indices.items():
        if d < start:
            continue
        g = m1[m1.index.date == d]
        t_sq = pd.Timestamp(f'{d} {cfg.square_off}')
        free = None
        for i in idx:
            ct = b.close_ts.iloc[i]
            if ct < pd.Timestamp(f'{d} {cfg.entry_from}') or ct > pd.Timestamp(f'{d} {cfg.entry_to}') or (free and ct < free):
                continue
            side = 1 if (b.Close.iloc[i] > hh.iloc[i] and vol_ok.iloc[i]) else                 -1 if (cfg.direction == 'both' and b.Close.iloc[i] < ll.iloc[i] and vol_ok.iloc[i]) else 0
            if not side:
                continue
            ep, et = fc.price_at(g, ct)
            if ep is None:
                continue
            R = cfg.stop_atr * a.iloc[i]
            xt, xp, why = fc.exit_scan(g, et, side, ep - side * R, ep + side * cfg.target_r * R, t_sq, 'ATR stop', f'{cfg.target_r:g}R target', 'square-off 15:15')
            trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode)))
            free = xt + pd.Timedelta(seconds=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
