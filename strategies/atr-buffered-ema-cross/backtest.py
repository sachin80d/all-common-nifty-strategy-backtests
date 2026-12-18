"""Dual EMA 9 / 21 with an ATR buffer and a 200-bar SMA filter — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json):
    Bars  : BAR_MINUTES (15) bars of NIFTY_F1 from 09:15, continuous; EMA 9, EMA 21, ATR(14), SMA(200).
    Entry : a bar closing ENTRY_FROM..LAST_ENTRY (09:45-13:30) where EMA9 − EMA21 rises above +GAMMA (0.25) × ATR (not above the bar
            before) and the close is above the SMA → buy at the next trade; the mirror → sell. One at a time.
    Exits : stop STOP_ATR (1.5) × the signal bar's ATR from the entry; a bar closing with EMA9 back through EMA21 → out at the next trade;
            EXIT_TIME 14:30.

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
    name: str = 'dual_ema_9_21_atr_buffer_sma200'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 15))
    fast: int = int(os.environ.get('FAST', 9))
    slow: int = int(os.environ.get('SLOW', 21))
    atr_period: int = int(os.environ.get('ATR_PERIOD', 14))
    gamma: float = float(os.environ.get('GAMMA', 0.25))
    trend_sma: int = int(os.environ.get('TREND_SMA', 200))
    stop_atr: float = float(os.environ.get('STOP_ATR', 1.5))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:45')
    last_entry: str = os.environ.get('LAST_ENTRY', '13:30')
    exit_time: str = os.environ.get('EXIT_TIME', '14:30')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=40)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    sp = ta.ema(b.Close, cfg.fast) - ta.ema(b.Close, cfg.slow)
    a, sma = ta.atr(b, cfg.atr_period), ta.sma(b.Close, cfg.trend_sma)
    t0, t1 = datetime.time.fromisoformat(cfg.entry_from), datetime.time.fromisoformat(cfg.last_entry)
    trades, busy = [], None
    for i in range(1, len(b)):
        ct = b.close_ts.iloc[i]
        if ct.date() < start or not t0 <= ct.time() <= t1 or (busy is not None and ct < busy):
            continue
        buf = cfg.gamma * a.iloc[i]
        up = sp.iloc[i] > buf and not sp.iloc[i - 1] > cfg.gamma * a.iloc[i - 1] and b.Close.iloc[i] > sma.iloc[i]
        dn = sp.iloc[i] < -buf and not sp.iloc[i - 1] < -cfg.gamma * a.iloc[i - 1] and b.Close.iloc[i] < sma.iloc[i]
        if not (up or dn):
            continue
        side = 1 if up else -1
        d = ct.date()
        g = m1[m1.index.date == d]
        ep, et = fc.price_at(g, ct)
        if ep is None:
            continue
        stop = ep - side * cfg.stop_atr * a.iloc[i]
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        cross = [b.close_ts.iloc[j] for j in range(i + 1, len(b)) if b.index[j].date() == d and (sp.iloc[j] < 0 if side > 0 else sp.iloc[j] > 0)]
        lim = min([t_end] + cross)
        xt, xp, why = fc.exit_scan(g, et, side, stop, None, lim, f'stop {cfg.stop_atr:g} ATR', '', 'EMA cross back' if lim < t_end else f'time {cfg.exit_time}')
        trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode)))
        busy = xt
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
