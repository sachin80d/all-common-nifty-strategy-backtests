"""Ichimoku (Tenkan/Kijun, Kumo, Chikou) + MACD divergence on hourly bars — NIFTY near-month futures, long only.

Rules (defaults in strategy.json):
    Bars  : BAR_MINUTES (60) bars of the back-adjusted rolled future from 09:15. Tenkan = mid of the 9-bar high / low, Kijun = mid
            of 26, Senkou A = (Tenkan + Kijun) / 2, Senkou B = mid of 52; the cloud at a bar = Senkou A / B from 26 bars earlier.
    Setup : at a bar close all five: close > the close 26 bars ago; Tenkan > Kijun; a bullish MACD(12,26,9) divergence (a confirmed
            pivot low, PIVOT 3 bars each side, below the previous pivot low with a higher MACD line) confirmed within DIV_LOOKBACK
            (30) bars; close above the cloud after closing inside / below it within KUMO_LOOKBACK (20) bars; Senkou A > Senkou B now.
    Entry : a NEW 5/5 (the bar before was not) → buy at the next trade; one trade at a time.
    Stop  : entry − Kijun when Kijun < entry, capped at 2 × ATR(14), at least 1 × ATR (2 × ATR when Kijun is not below).
    Exit  : target RR (3.5) × the stop distance, or the first trade after MAX_BARS (105) bars. Across rolls on the back-adjusted
            series (2 extra orders per roll).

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
    name: str = 'ichimoku_tk_kumo_chikou_1h'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 60))
    tenkan: int = int(os.environ.get('TENKAN', 9))
    kijun: int = int(os.environ.get('KIJUN', 26))
    senkou_b: int = int(os.environ.get('SENKOU_B', 52))
    pivot: int = int(os.environ.get('PIVOT', 3))
    div_lookback: int = int(os.environ.get('DIV_LOOKBACK', 30))
    kumo_lookback: int = int(os.environ.get('KUMO_LOOKBACK', 20))
    rr: float = float(os.environ.get('RR', 3.5))
    max_bars: int = int(os.environ.get('MAX_BARS', 105))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1, rolls = fc.load_adjusted()
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=90)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    mid = lambda n: (b.High.rolling(n).max() + b.Low.rolling(n).min()) / 2
    tk, kj = mid(cfg.tenkan), mid(cfg.kijun)
    sa_now, sb_now = (tk + kj) / 2, mid(cfg.senkou_b)
    sa, sb = sa_now.shift(cfg.kijun), sb_now.shift(cfg.kijun)
    top = np.maximum(sa, sb)
    macd, _, _ = ta.macd(b.Close)
    a = ta.atr(b, 14)
    L, P = b.Low.values, cfg.pivot
    piv = []                                          # (confirm index, low, macd)
    div_at = np.zeros(len(b), dtype=bool)
    for i in range(2 * P, len(b)):
        j = i - P
        if L[j] < L[j - P:j].min() and L[j] < L[j + 1:i + 1].min():
            if piv and L[j] < piv[-1][1] and macd.iloc[j] > piv[-1][2]:
                div_at[i] = True
            piv.append((i, L[j], macd.iloc[j]))
    last_div = pd.Series(np.where(div_at, np.arange(len(b)), np.nan)).ffill().values
    above = b.Close > top
    was_in = (~above).rolling(cfg.kumo_lookback).max().shift().fillna(0).astype(bool)
    ok = (b.Close > b.Close.shift(cfg.kijun)) & (tk > kj) & (np.arange(len(b)) - last_div <= cfg.div_lookback) & above & was_in & (sa_now > sb_now)
    ok = ok.fillna(False).values
    trades, busy = [], None
    for i in range(1, len(b)):
        ct = b.close_ts.iloc[i]
        if not ok[i] or ok[i - 1] or ct.date() < start or (busy is not None and ct < busy):
            continue
        ep, et = fc.price_at(m1, ct)
        if ep is None:
            continue
        A = a.iloc[i]
        dist = min(ep - kj.iloc[i], 2 * A) if kj.iloc[i] < ep else 2 * A
        dist = max(dist, A)
        stop, tgt = ep - dist, ep + cfg.rr * dist
        t_lim = b.close_ts.iloc[min(i + cfg.max_bars, len(b) - 1)]
        w = m1[(m1.index >= et) & (m1.index < t_lim)]
        hs, ht = w[w.Low <= stop], w[w.High >= tgt]
        ts_, tt_ = (hs.index[0] if len(hs) else None), (ht.index[0] if len(ht) else None)
        if ts_ is not None and (tt_ is None or ts_ <= tt_):
            xt, xp, why = ts_, min(stop, float(m1.Open[ts_])), 'stop'
        elif tt_ is not None:
            xt, xp, why = tt_, max(tgt, float(m1.Open[tt_])), 'target'
        else:
            xp, xt = fc.price_at(m1, t_lim)
            if xp is None:
                xt, xp = m1.index[-1], float(m1.Close.iloc[-1])
            why = f'{cfg.max_bars}-bar time stop'
        trades.append(fc.trade_row(CHARGES, et, xt, 1, ep, xp, why, fc.lot(et.date(), cfg.lot_mode), rolls=fc.n_rolls(rolls, et, xt)))
        busy = xt
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
