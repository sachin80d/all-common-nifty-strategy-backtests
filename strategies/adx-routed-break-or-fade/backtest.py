"""ADX regime router: opening-range breakout when trending, VWAP fade when ranging — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json): BAR_MIN (5) bars of NIFTY_F1 carried across sessions from the first test day;
Wilder ADX(ADX_N 14) and ATR(14) of those bars; session VWAP (F1 volume) at each bar's close. Opening range = high / low to OR_END (09:30).
At a bar close from 09:30 to LAST_ENTRY (14:30), flat, fewer than MAX_TRADES (2) today:
    ADX ≥ ADX_TREND (25): close > OR high and > VWAP → buy; close < OR low and < VWAP → sell; once a day. Stop: the other side of the range.
    ADX < ADX_RANGE (20): close > VWAP + STRETCH_ATR (1) × ATR → sell; < VWAP − 1 ATR → buy. Target: a touch of the live VWAP;
    stop STOP_ATR (0.5) × ATR against the entry.
Filled at the next trade; exits on 1-min bars (stop first on a minute touching both); EXIT_TIME 15:15.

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
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'adx_regime_router_orb_or_vwap_fade'
    adx_n: int = int(os.environ.get('ADX_N', 14))
    adx_trend: float = float(os.environ.get('ADX_TREND', 25))
    adx_range: float = float(os.environ.get('ADX_RANGE', 20))
    or_end: str = os.environ.get('OR_END', '09:30')
    stretch_atr: float = float(os.environ.get('STRETCH_ATR', 1.0))
    stop_atr: float = float(os.environ.get('STOP_ATR', 0.5))
    last_entry: str = os.environ.get('LAST_ENTRY', '14:30')
    max_trades: int = int(os.environ.get('MAX_TRADES', 2))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    bar_min: int = int(os.environ.get('BAR_MIN', 5))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_min)
    adx, _, _ = ta.adx(b, cfg.adx_n)
    atr = ta.atr(b, cfg.adx_n)
    vw = ta.vwap(m1)
    b['adx'], b['atr'] = adx.values, atr.values
    b['vwap'] = vw.reindex(b.close_ts - pd.Timedelta(minutes=1)).values
    trades = []
    for d, bd in b.groupby(b.index.date):
        g = m1[m1.index.date == d]
        vwd = vw[vw.index.date == d]
        t_or, t_end = pd.Timestamp(f'{d} {cfg.or_end}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        r = g[g.index < t_or]
        if r.empty:
            continue
        hi, lo = r.High.max(), r.Low.min()
        free, n, orb_done = None, 0, False
        for _, x in bd.iterrows():
            ct = x.close_ts
            if ct < t_or or ct > pd.Timestamp(f'{d} {cfg.last_entry}') or n >= cfg.max_trades or (free and ct < free):
                continue
            if not np.isfinite(x.adx) or not np.isfinite(x.vwap):
                continue
            side = 0
            if x.adx >= cfg.adx_trend and not orb_done:
                side = 1 if (x.Close > hi and x.Close > x.vwap) else -1 if (x.Close < lo and x.Close < x.vwap) else 0
                kind = 'orb'
            elif x.adx < cfg.adx_range:
                side = -1 if x.Close > x.vwap + cfg.stretch_atr * x.atr else 1 if x.Close < x.vwap - cfg.stretch_atr * x.atr else 0
                kind = 'fade'
            if not side:
                continue
            ep, et = fc.price_at(g, ct)
            if ep is None:
                continue
            if kind == 'orb':
                orb_done = True
                xt, xp, why = fc.exit_scan(g, et, side, lo if side > 0 else hi, None, t_end, 'OR far side', None, 'time')
            else:
                stop = ep - side * cfg.stop_atr * x.atr
                w = g[(g.index >= et) & (g.index < t_end)]
                xt = None
                for t, o, h, l in zip(w.index, w.Open.values, w.High.values, w.Low.values):
                    if (l <= stop) if side > 0 else (h >= stop):
                        xt, xp, why = t, (stop if t == et else (min(stop, o) if side > 0 else max(stop, o))), 'fade stop'; break
                    v = vwd.get(t - pd.Timedelta(minutes=1), np.nan)
                    if t != et and np.isfinite(v) and ((h >= v) if side > 0 else (l <= v)):
                        xt, xp, why = t, (max(v, o) if side > 0 else min(v, o)), 'VWAP touch'; break
                if xt is None:
                    xt, xp, why = fc.exit_scan(g, t_end, side, None, None, t_end, time_why='time')
            trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode), regime=kind))
            n += 1
            free = xt + pd.Timedelta(minutes=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
