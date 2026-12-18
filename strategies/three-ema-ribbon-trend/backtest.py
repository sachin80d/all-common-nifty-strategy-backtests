"""EMA 4/11/18 ribbon with slope, acceleration, ADX and body filters; EMA-11 trailing stop — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json): BAR_MINUTES (5) session-anchored bars of the back-adjusted rolled future,
continuous across sessions (WARMUP_DAYS 7). Long when a bar closing ENTRY_FROM..ENTRY_TO (09:30..15:00) has: close above EMA 4, 11, 18
and 4 > 11 > 18; EMA4 − EMA18 > SPREAD_ATR (0.5) × ATR(14); EMA11's SLOPE_BARS (3)-bar rise ≥ MID_SLOPE_ATR (0.3) × ATR and EMA18's ≥
SLOW_SLOPE_ATR (0.2) × ATR, with the mid slope steeper; EMA11's one-bar change larger than the bar before; ADX(14) > ADX_MIN (20); a
bullish body ≥ BODY_RATIO (0.6) of the range. Short mirrors. Filled at the next trade; one position at a time. Stop: a trade below EMA11
of the last closed bar (above for a short), at the level or the worse open — the trail. SQUARE_OFF 15:15. No target.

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
    name: str = 'ema_4_11_18_ribbon_adx_slope'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    ema_fast: int = int(os.environ.get('EMA_FAST', 4))
    ema_mid: int = int(os.environ.get('EMA_MID', 11))
    ema_slow: int = int(os.environ.get('EMA_SLOW', 18))
    spread_atr: float = float(os.environ.get('SPREAD_ATR', 0.5))
    slope_bars: int = int(os.environ.get('SLOPE_BARS', 3))
    mid_slope_atr: float = float(os.environ.get('MID_SLOPE_ATR', 0.3))
    slow_slope_atr: float = float(os.environ.get('SLOW_SLOPE_ATR', 0.2))
    adx_min: float = float(os.environ.get('ADX_MIN', 20.0))
    body_ratio: float = float(os.environ.get('BODY_RATIO', 0.6))
    direction: str = os.environ.get('DIRECTION', 'both')
    entry_from: str = os.environ.get('ENTRY_FROM', '09:30')
    entry_to: str = os.environ.get('ENTRY_TO', '15:00')
    square_off: str = os.environ.get('SQUARE_OFF', '15:15')
    warmup_days: int = int(os.environ.get('WARMUP_DAYS', 7))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1, _ = fc.load_adjusted()
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=cfg.warmup_days * 2 + 4)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    c = b.Close
    e4, e11, e18 = ta.ema(c, cfg.ema_fast), ta.ema(c, cfg.ema_mid), ta.ema(c, cfg.ema_slow)
    a = ta.atr(b, 14)
    adx = ta.adx(b, 14)[0]
    s11, s18 = e11 - e11.shift(cfg.slope_bars), e18 - e18.shift(cfg.slope_bars)
    d11 = e11.diff()
    rng = (b.High - b.Low).replace(0, np.nan)
    body = (b.Close - b.Open) / rng
    L = ((c > e4) & (c > e11) & (c > e18) & (e4 > e11) & (e11 > e18) & (e4 - e18 > cfg.spread_atr * a) & (s11 >= cfg.mid_slope_atr * a)
         & (s18 >= cfg.slow_slope_atr * a) & (s11 > s18) & (d11 > d11.shift()) & (adx > cfg.adx_min) & (body >= cfg.body_ratio))
    S = ((c < e4) & (c < e11) & (c < e18) & (e4 < e11) & (e11 < e18) & (e18 - e4 > cfg.spread_atr * a) & (-s11 >= cfg.mid_slope_atr * a)
         & (-s18 >= cfg.slow_slope_atr * a) & (-s11 > -s18) & (d11 < d11.shift()) & (adx > cfg.adx_min) & (-body >= cfg.body_ratio))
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
            side = 1 if (L.iloc[i] and cfg.direction != 'short') else -1 if (S.iloc[i] and cfg.direction != 'long') else 0
            if not side:
                continue
            ep, et = fc.price_at(g, ct)
            if ep is None:
                continue
            out = None
            w = g[(g.index >= et) & (g.index < t_sq)]
            bi = np.searchsorted(b.close_ts.values, w.index.values, side='right') - 1     # last closed bar at each minute
            for t, o, hgh, low, k in zip(w.index, w.Open.values, w.High.values, w.Low.values, bi):
                stop = e11.iloc[k]
                fill = o if t != et else ep
                if (low < stop) if side > 0 else (hgh > stop):
                    out = (t, min(stop, fill) if side > 0 else max(stop, fill), 'EMA 11 breach'); break
            if out is None:
                x = g[g.index >= t_sq]
                out = (x.index[0], float(x.Open.iloc[0]), 'square-off 15:15') if len(x) else (g.index[-1], float(g.Close.iloc[-1]), 'square-off 15:15')
            trades.append(fc.trade_row(CHARGES, et, out[0], side, ep, out[1], out[2], fc.lot(d, cfg.lot_mode)))
            free = out[0] + pd.Timedelta(seconds=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
