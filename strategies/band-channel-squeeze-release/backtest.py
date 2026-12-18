"""Bollinger / Keltner squeeze release with MACD direction — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json; MODE intraday):
    Bars  : BAR_MINUTES (15) bars of NIFTY_F1 from 09:15, continuous across sessions.
    Squeeze: BB(BB_PERIOD 20, BB_STD 2) entirely inside KC(EMA KC_PERIOD 20 ± KC_MULT 1.5 × Wilder ATR 20).
    Signal: squeeze on at the previous bar's close and off at this one's; MACD(12, 26, 9) histogram > 0 →
            long, < 0 → short. Release bars closing ENTRY_FROM..LAST_ENTRY (09:30-14:45).
    Entry : 1 future at the next trade after the release bar (none if that price is beyond the stop).
    Stop  : the Bollinger middle at the release bar.
    Exit  : after a bar closes below EMA(TRAIL_EMA 8) (long; above for a short), the first trade through that
            bar's low (high) exits; a newer such bar replaces it; EXIT_TIME 15:15. One trade at a time.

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
    name: str = 'bb_kc_squeeze_release_momentum'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 15))
    bb_period: int = int(os.environ.get('BB_PERIOD', 20))
    bb_std: float = float(os.environ.get('BB_STD', 2.0))
    kc_period: int = int(os.environ.get('KC_PERIOD', 20))
    kc_mult: float = float(os.environ.get('KC_MULT', 1.5))
    trail_ema: int = int(os.environ.get('TRAIL_EMA', 8))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:30')
    last_entry: str = os.environ.get('LAST_ENTRY', '14:45')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=20)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    mid, up, lo = ta.bbands(b.Close, cfg.bb_period, cfg.bb_std)
    kcm, a = ta.ema(b.Close, cfg.kc_period), ta.atr(b, cfg.kc_period)
    sq = (up < kcm + cfg.kc_mult * a) & (lo > kcm - cfg.kc_mult * a)
    _, _, hist = ta.macd(b.Close)
    e8 = ta.ema(b.Close, cfg.trail_ema)
    t0, t1 = datetime.time.fromisoformat(cfg.entry_from), datetime.time.fromisoformat(cfg.last_entry)
    trades, busy_until = [], None
    for i in range(1, len(b)):
        ct = b.close_ts.iloc[i]
        if ct.date() < start or not (sq.iloc[i - 1] and not sq.iloc[i]) or not t0 <= ct.time() <= t1:
            continue
        if busy_until is not None and ct < busy_until:
            continue
        side = 1 if hist.iloc[i] > 0 else -1 if hist.iloc[i] < 0 else 0
        if not side:
            continue
        d = ct.date()
        g = m1[m1.index.date == d]
        ep, et = fc.price_at(g, ct)
        stop = mid.iloc[i]
        if ep is None or (ep - stop) * side <= 0:
            continue
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        out, trig, j = None, None, i + 1
        cur = et
        while j < len(b) and b.index[j].date() == d and out is None:
            bt, bc = b.index[j], b.close_ts.iloc[j]
            w = g[(g.index >= max(cur, bt)) & (g.index < min(bc, t_end))]
            for t, o, h, l in zip(w.index, w.Open, w.High, w.Low):
                if (l <= stop) if side > 0 else (h >= stop):
                    out = (t, stop if t == et else (min(stop, o) if side > 0 else max(stop, o)), 'stop (BB middle)'); break
                if trig is not None and ((l < trig) if side > 0 else (h > trig)):
                    out = (t, min(trig, o) if side > 0 else max(trig, o), f'EMA {cfg.trail_ema} exit'); break
            if out or bc >= t_end:
                break
            if (b.Close.iloc[j] < e8.iloc[j]) if side > 0 else (b.Close.iloc[j] > e8.iloc[j]):
                trig = b.Low.iloc[j] if side > 0 else b.High.iloc[j]
            j += 1
        if out is None:
            xp, xt = fc.price_at(g, t_end)
            out = (xt, xp, f'time {cfg.exit_time}') if xp is not None else (g.index[-1], float(g.Close.iloc[-1]), f'time {cfg.exit_time}')
        trades.append(fc.trade_row(CHARGES, et, out[0], side, ep, out[1], out[2], fc.lot(d, cfg.lot_mode)))
        busy_until = out[0]
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
