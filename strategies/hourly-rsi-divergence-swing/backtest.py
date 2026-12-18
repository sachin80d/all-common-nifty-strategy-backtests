"""RSI(14) divergence at confirmed hourly swings — NIFTY near-month futures, positional.

Rules (defaults in strategy.json):
    Bars  : BAR_MINUTES (60) bars of the back-adjusted rolled future from 09:15, continuous; RSI(RSI_PERIOD 14), Wilder.
    Swings: a swing low = a bar whose low is below the lows of SWING_WINDOW (5) bars on each side, known when the 5th bar after
            it closes; swing highs likewise.
    Entry : a confirmed swing low below the previous swing low with a higher RSI (bullish divergence) → buy at the next trade
            after the confirming bar; a higher swing high with a lower RSI → sell (DIRECTION both). One position at a time.
    Exits : SL_PCT (2) % against, TP_PCT (4) % in favour, on the whole trade across rolls (back-adjusted series; 2 extra
            orders per roll). No time exit.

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
    name: str = 'rsi_divergence_swing_confirmed'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 60))
    rsi_period: int = int(os.environ.get('RSI_PERIOD', 14))
    swing_window: int = int(os.environ.get('SWING_WINDOW', 5))
    sl_pct: float = float(os.environ.get('SL_PCT', 2.0))
    tp_pct: float = float(os.environ.get('TP_PCT', 4.0))
    direction: str = os.environ.get('DIRECTION', 'both')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1, rolls = fc.load_adjusted()
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=60)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    r = ta.rsi(b.Close, cfg.rsi_period).values
    H, L = b.High.values, b.Low.values
    W = cfg.swing_window
    lows, highs, trades, busy = [], [], [], None
    for i in range(2 * W, len(b)):
        j = i - W                                         # candidate swing bar, confirmed at bar i's close
        ct = b.close_ts.iloc[i]
        sig = 0
        if L[j] < L[j - W:j].min() and L[j] < L[j + 1:i + 1].min():
            if lows and L[j] < lows[-1][1] and r[j] > lows[-1][2]:
                sig = 1
            lows.append((j, L[j], r[j]))
        if H[j] > H[j - W:j].max() and H[j] > H[j + 1:i + 1].max():
            if highs and H[j] > highs[-1][1] and r[j] < highs[-1][2]:
                sig = -1 if not sig else sig
            highs.append((j, H[j], r[j]))
        if not sig or ct.date() < start or (busy is not None and ct < busy):
            continue
        if (sig > 0 and cfg.direction == 'short_only') or (sig < 0 and cfg.direction == 'long_only'):
            continue
        ep, et = fc.price_at(m1, ct)
        if ep is None:
            continue
        stop, tgt = ep * (1 - sig * cfg.sl_pct / 100), ep * (1 + sig * cfg.tp_pct / 100)
        w = m1[m1.index >= et]
        hs = w[(w.Low <= stop) if sig > 0 else (w.High >= stop)]
        ht = w[(w.High >= tgt) if sig > 0 else (w.Low <= tgt)]
        t_s = hs.index[0] if len(hs) else None
        t_t = ht.index[0] if len(ht) else None
        if t_s is not None and (t_t is None or t_s <= t_t):
            o = float(m1.Open[t_s])
            xt, xp, why = t_s, (min(stop, o) if sig > 0 else max(stop, o)), f'stop {cfg.sl_pct:g}%'
        elif t_t is not None:
            o = float(m1.Open[t_t])
            xt, xp, why = t_t, (max(tgt, o) if sig > 0 else min(tgt, o)), f'target {cfg.tp_pct:g}%'
        else:
            xt, xp, why = m1.index[-1], float(m1.Close.iloc[-1]), 'end of test'
        trades.append(fc.trade_row(CHARGES, et, xt, sig, ep, xp, why, fc.lot(et.date(), cfg.lot_mode), rolls=fc.n_rolls(rolls, et, xt)))
        busy = xt
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
