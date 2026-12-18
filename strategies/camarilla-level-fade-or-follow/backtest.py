"""Camarilla H3/L3 fade and H4/L4 breakout — NIFTY near-month futures, intraday, one trade a day.

Rules (defaults in strategy.json):
    Levels: previous NIFTY_F1 session H, L, C (R = H − L): H3/L3 = C ± 1.1R/4, H4/L4 = C ± 1.1R/2,
            H5 = H/L × C, L5 = C − (H5 − C), pivot = (H + L + C)/3.
    Bars  : BAR_MINUTES (5) bars from 09:15; EMA(EMA_FILTER 20) of closes across sessions.
    Breakout: a bar closes above H4 (and above the EMA) → buy at the next trade; below L4 (and below the
            EMA) → sell. Stop H3 / L3; target BREAKOUT_RR (2) × the risk ('rr') or H5 / L5 ('h5').
    Fade  : only if the session opened between L3 and H3: a bar trades ≥ H3 and closes back below → sell;
            ≤ L3 and closes back above → buy. Stop H4 / L4; target the other side's L3 / H3 ('opposite') or
            the pivot.
    Window: signal bars closing up to LAST_ENTRY (14:30); the first signal is the only trade (skipped if
            the entry price is already past its stop or target). Exit: stop / target (1-min bars, at the
            level or the worse open; a minute touching both is a stop) or EXIT_TIME (15:15).

    python backtest.py 2021-10-01 2026-09-30
"""
import datetime
import os
import sys
from dataclasses import dataclass

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'camarilla_h3l3_fade_h4l4_breakout'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    ema_filter: int = int(os.environ.get('EMA_FILTER', 20))
    breakout_target: str = os.environ.get('BREAKOUT_TARGET', 'rr')
    breakout_rr: float = float(os.environ.get('BREAKOUT_RR', 2.0))
    reversal_target: str = os.environ.get('REVERSAL_TARGET', 'opposite')
    last_entry: str = os.environ.get('LAST_ENTRY', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=10)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    b['ema'] = ta.ema(b.Close, cfg.ema_filter) if cfg.ema_filter > 0 else float('nan')
    dd = ta.daily(m1)
    dd.index = dd.index.date
    days = sorted(set(m1.index.date))
    trades = []
    for k, d in enumerate(days):
        if d < start or k == 0:
            continue
        p = dd.loc[days[k - 1]]
        H, L, C = p.High, p.Low, p.Close
        R = H - L
        h3, l3, h4, l4 = C + 1.1 * R / 4, C - 1.1 * R / 4, C + 1.1 * R / 2, C - 1.1 * R / 2
        h5 = H / L * C
        l5, piv = C - (h5 - C), (H + L + C) / 3
        g = m1[m1.index.date == d]
        bd = b[b.index.date == d]
        opened_inside = l3 < g.Open.iloc[0] < h3
        sig = None
        for t, r in bd.iterrows():
            if r.close_ts > pd.Timestamp(f'{d} {cfg.last_entry}'):
                break
            ok_up = cfg.ema_filter <= 0 or r.Close > r.ema
            ok_dn = cfg.ema_filter <= 0 or r.Close < r.ema
            if r.Close > h4 and ok_up:
                sig = (1, r.close_ts, h3, h5 if cfg.breakout_target == 'h5' else None, 'breakout'); break
            if r.Close < l4 and ok_dn:
                sig = (-1, r.close_ts, l3, l5 if cfg.breakout_target == 'h5' else None, 'breakout'); break
            if opened_inside and r.High >= h3 and r.Close < h3:
                sig = (-1, r.close_ts, h4, l3 if cfg.reversal_target == 'opposite' else piv, 'fade'); break
            if opened_inside and r.Low <= l3 and r.Close > l3:
                sig = (1, r.close_ts, l4, h3 if cfg.reversal_target == 'opposite' else piv, 'fade'); break
        if sig is None:
            continue
        side, ts, stop, tgt, kind = sig
        ep, et = fc.price_at(g, ts)
        if ep is None:
            continue
        if tgt is None:
            tgt = ep + side * cfg.breakout_rr * abs(ep - stop)
        if (ep - stop) * side <= 0 or (tgt - ep) * side <= 0:
            continue
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        w = g[(g.index >= et) & (g.index < t_end)]
        out = None
        for t, o, h, l in zip(w.index, w.Open, w.High, w.Low):
            if (l <= stop) if side > 0 else (h >= stop):
                out = (t, min(stop, o) if side > 0 else max(stop, o), f'stop ({kind})'); break
            if (h >= tgt) if side > 0 else (l <= tgt):
                out = (t, max(tgt, o) if side > 0 else min(tgt, o), f'target ({kind})'); break
        if out is None:
            xp, xt = fc.price_at(g, t_end)
            if xp is None:                                     # short session: its last print
                xp, xt = float(g.Close.iloc[-1]), g.index[-1]
            out = (xt, xp, f'time {cfg.exit_time}')
        trades.append(fc.trade_row(CHARGES, et, out[0], side, ep, out[1], out[2], fc.lot(d, cfg.lot_mode)))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
