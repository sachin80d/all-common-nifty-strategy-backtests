"""Five-filter trend confluence (HTF EMAs, Supertrend, 20-bar breakout, ADX, ATR%) — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json): BAR_MINUTES (15) and HTF_MINUTES (60) session-anchored bars of the back-adjusted
rolled future, continuous across sessions (WARMUP_DAYS 25 before the test). Long on a signal bar closing ENTRY_START..ENTRY_CUTOFF
(09:30..14:45) when: the last closed HTF bar has EMA(HTF_FAST 20) > EMA(HTF_SLOW 50) and the slow EMA rising; Supertrend(ST_PERIOD 10,
ST_MULT 3) up; close > the highest high of the previous BREAKOUT_LENGTH (20) bars; ADX(14) ≥ ADX_THRESHOLD (20); ATR(14) / close ≥
MIN_ATR_PCT (0.1) %. Short mirrors (DIRECTION both). Filled at the next trade. Stop STOP_ATR (1.5) × ATR from the fill; once a 1-min bar
runs BREAKEVEN_ATR (1) × ATR in favour the stop moves to the fill (that same bar re-checked against it). A bar closing through the
Supertrend (flip) exits at the next trade; SQUARE_OFF 15:15. One position at a time, ≤ MAX_TRADES_PER_DAY (3) entries, none once the
day's closed losses reach DAILY_LOSS_R (2) stop distances.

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
    name: str = 'trend_confluence_supertrend_donchian_adx'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 15))
    htf_minutes: int = int(os.environ.get('HTF_MINUTES', 60))
    htf_fast: int = int(os.environ.get('HTF_FAST', 20))
    htf_slow: int = int(os.environ.get('HTF_SLOW', 50))
    st_period: int = int(os.environ.get('ST_PERIOD', 10))
    st_mult: float = float(os.environ.get('ST_MULT', 3.0))
    breakout_length: int = int(os.environ.get('BREAKOUT_LENGTH', 20))
    adx_period: int = int(os.environ.get('ADX_PERIOD', 14))
    adx_threshold: float = float(os.environ.get('ADX_THRESHOLD', 20.0))
    atr_period: int = int(os.environ.get('ATR_PERIOD', 14))
    min_atr_pct: float = float(os.environ.get('MIN_ATR_PCT', 0.1))
    stop_atr: float = float(os.environ.get('STOP_ATR', 1.5))
    breakeven_atr: float = float(os.environ.get('BREAKEVEN_ATR', 1.0))
    direction: str = os.environ.get('DIRECTION', 'both')
    entry_start: str = os.environ.get('ENTRY_START', '09:30')
    entry_cutoff: str = os.environ.get('ENTRY_CUTOFF', '14:45')
    square_off: str = os.environ.get('SQUARE_OFF', '15:15')
    max_trades_per_day: int = int(os.environ.get('MAX_TRADES_PER_DAY', 3))
    daily_loss_r: float = float(os.environ.get('DAILY_LOSS_R', 2.0))
    warmup_days: int = int(os.environ.get('WARMUP_DAYS', 25))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1, _ = fc.load_adjusted()
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=int(cfg.warmup_days * 1.5) + 7)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    h = fc.session_bars(m1, cfg.htf_minutes)
    ef, es = ta.ema(h.Close, cfg.htf_fast), ta.ema(h.Close, cfg.htf_slow)
    htf = pd.DataFrame({'t': h.close_ts.values, 'up': ((ef > es) & (es > es.shift())).values, 'dn': ((ef < es) & (es < es.shift())).values})
    std, stl = ta.supertrend(b, cfg.st_period, cfg.st_mult)
    hh, ll = b.High.rolling(cfg.breakout_length).max().shift(), b.Low.rolling(cfg.breakout_length).min().shift()
    adx = ta.adx(b, cfg.adx_period)[0]
    atr = ta.atr(b, cfg.atr_period)
    hi = np.searchsorted(htf.t.values, b.close_ts.values, side='right') - 1
    trades = []
    for d, idx in b.groupby(b.index.date).indices.items():
        if d < start:
            continue
        g = m1[m1.index.date == d]
        t_sq = pd.Timestamp(f'{d} {cfg.square_off}')
        free, n, loss_r = None, 0, 0.0
        for i in idx:
            ct = b.close_ts.iloc[i]
            if ct < pd.Timestamp(f'{d} {cfg.entry_start}') or ct > pd.Timestamp(f'{d} {cfg.entry_cutoff}'):
                continue
            if (free and ct < free) or n >= cfg.max_trades_per_day or loss_r >= cfg.daily_loss_r or hi[i] < 0:
                continue
            c, a = b.Close.iloc[i], atr.iloc[i]
            if not (np.isfinite(adx.iloc[i]) and adx.iloc[i] >= cfg.adx_threshold and a / c * 100 >= cfg.min_atr_pct):
                continue
            side = 0
            if cfg.direction in ('both', 'long') and htf.up.iloc[hi[i]] and std.iloc[i] > 0 and c > hh.iloc[i]:
                side = 1
            elif cfg.direction in ('both', 'short') and htf.dn.iloc[hi[i]] and std.iloc[i] < 0 and c < ll.iloc[i]:
                side = -1
            if not side:
                continue
            ep, et = fc.price_at(g, ct)
            if ep is None:
                continue
            R = cfg.stop_atr * a
            stop, be = ep - side * R, False
            flips = [b.close_ts.iloc[j] for j in idx if j > i and b.close_ts.iloc[j] <= t_sq and std.iloc[j] != side]
            t_end = min([t_sq] + flips[:1])
            out = None
            w = g[(g.index >= et) & (g.index < t_end)]
            for t, o, hgh, low in zip(w.index, w.Open.values, w.High.values, w.Low.values):
                fill = o if t != et else ep
                if (low <= stop) if side > 0 else (hgh >= stop):
                    out = (t, min(stop, fill) if side > 0 else max(stop, fill), 'breakeven stop' if be else 'ATR stop'); break
                if not be and ((hgh - ep) if side > 0 else (ep - low)) >= cfg.breakeven_atr * a:
                    be, stop = True, ep
                    if (low <= stop) if side > 0 else (hgh >= stop):
                        out = (t, stop, 'breakeven stop'); break
            if out is None:
                x = g[g.index >= t_end]
                out = (x.index[0], float(x.Open.iloc[0]), 'square-off 15:15' if t_end == t_sq else 'Supertrend flip') if len(x) else                       (g.index[-1], float(g.Close.iloc[-1]), 'square-off 15:15')
            trades.append(fc.trade_row(CHARGES, et, out[0], side, ep, out[1], out[2], fc.lot(d, cfg.lot_mode)))
            n += 1
            pnl = (out[1] - ep) * side
            if pnl < 0:
                loss_r += -pnl / R
            free = out[0] + pd.Timedelta(minutes=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
