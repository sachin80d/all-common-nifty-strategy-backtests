"""Zigzag ellipse tangent breakout: after a pivot-to-pivot leg, a close through the quarter-ellipse's tangent line buys the
counter-direction ATM option — NIFTY weekly options, intraday.

Rules (defaults in strategy.json): BAR_MIN (5) session-anchored bars of the back-adjusted rolled future, continuous
(WARMUP_DAYS 5). Pivot high: high ≥ the PIVOT_BARS (25) highs before and > the 25 after (known 25 bars later); pivot low mirrors. A pivot
high confirmed after a pivot low (an up-leg) gives a quarter ellipse centred at (low's bar, high's price), a = bars low→high, b = low −
high: points (low bar + a·sin θ, high + b·cos θ), θ = 0..90° whole degrees, bar positions floored, repeats dropped; a down-leg mirrors. The
tangent point = the sample where the price travelled from the leg start most nearly equals the travel still to the leg end; the line
through it has the ellipse's slope there, −(b² x) / (a² y) (x, y from the centre), extended bar by bar. After an up-leg, the first close
BELOW the line (scanned from the second pivot's bar; acted on when known — the confirmation bar at the earliest) buys the ATM put (strike
nearest the parity forward, nearest weekly) at that bar's close; after a down-leg the first close ABOVE buys the ATM call. Only ENTRY_START..
LAST_ENTRY (09:30..14:45), one position at a time, each ellipse once (MAX_CROSS_AGE_BARS 0 = no age limit). Stop −SL_PCT (30) %, target
+TARGET_PCT (60) % of the premium (the level, or the worse / better open); EXIT_TIME 15:15.

    python backtest.py 2021-10-01 2026-09-30
"""
import datetime
import math
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import intra_options as io                    # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'ellipse_tangent_zigzag_breakout'
    bar_min: int = int(os.environ.get('BAR_MIN', 5))
    pivot_bars: int = int(os.environ.get('PIVOT_BARS', 25))
    entry_start: str = os.environ.get('ENTRY_START', '09:30')
    last_entry: str = os.environ.get('LAST_ENTRY', '14:45')
    sl_pct: float = float(os.environ.get('SL_PCT', 30))
    target_pct: float = float(os.environ.get('TARGET_PCT', 60))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    max_cross_age_bars: int = int(os.environ.get('MAX_CROSS_AGE_BARS', 0))
    warmup_days: int = int(os.environ.get('WARMUP_DAYS', 5))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def tangent_line(i0, p0, i1, p1):
    """Quarter ellipse from (i0, p0) to (i1, p1), centred at (i0, p1); returns (x_t, y_t, slope) in bar / price units."""
    a, b = i1 - i0, p0 - p1
    pts, seen = [], set()
    for deg in range(91):
        th = math.radians(deg)
        x = i0 + math.floor(a * math.sin(th))
        if x in seen:
            continue
        seen.add(x)
        pts.append((x, p1 + b * math.cos(th), th))
    best = min(pts, key=lambda q: abs(abs(q[1] - p0) - abs(p1 - q[1])))
    xr, yr = best[0] - i0, best[1] - p1
    if abs(yr) < 1e-9:
        return None
    return best[0], best[1], -(b * b * xr) / (a * a * yr)


def run_period(cfg, start, end):
    m1, _ = fc.load_adjusted()
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=cfg.warmup_days * 2 + 4)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_min)
    H, L, C = b.High.values, b.Low.values, b.Close.values
    n, P = len(b), cfg.pivot_bars
    piv = []                                                     # (bar, kind, price), in bar order
    for j in range(P, n - P):
        if H[j] >= H[j - P:j].max() and H[j] > H[j + 1:j + P + 1].max():
            piv.append((j, 'H', H[j]))
        if L[j] <= L[j - P:j].min() and L[j] < L[j + 1:j + P + 1].min():
            piv.append((j, 'L', L[j]))
    sigs = []                                                    # (signal bar, side)
    for (j0, k0, p0), (j1, k1, p1) in zip(piv, piv[1:]):
        if k0 == k1 or j1 <= j0:
            continue
        tl = tangent_line(j0, p0, j1, p1)
        if tl is None:
            continue
        xt, yt, sl = tl
        conf = j1 + P
        for j in range(j1, n):
            line = yt + sl * (j - xt)
            if (k1 == 'H' and C[j] < line) or (k1 == 'L' and C[j] > line):
                if cfg.max_cross_age_bars and max(j, conf) - j > cfg.max_cross_age_bars:
                    break
                sigs.append((max(j, conf), -1 if k1 == 'H' else 1)); break
            if j > conf + 200:
                break
    sigs.sort()
    trades, free, last_day, day = [], None, None, None
    for j, side in sigs:
        ct = b.close_ts.iloc[j]
        d = ct.date()
        if d < start or d > end or not (pd.Timestamp(f'{d} {cfg.entry_start}') <= ct <= pd.Timestamp(f'{d} {cfg.last_entry}')) or (free and ct < free):
            continue
        if last_day != d:
            day, last_day = io.Day(d), d
        if not day.ok:
            continue
        K = day.atm(ct)
        if K is None:
            continue
        s = day.sym(K, 'CE' if side > 0 else 'PE')
        e = day.at(s, ct)
        if not e:
            continue
        bb = day.bars(s)
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        stop, tgt = e * (1 - cfg.sl_pct / 100), e * (1 + cfg.target_pct / 100)
        w = bb[(bb.index >= ct) & (bb.index < t_end)]
        out = None
        for t, o, h, l in zip(w.index, w.Open.values, w.High.values, w.Low.values):
            if l <= stop:
                out = (t, stop if t == ct else min(stop, o), 'stop'); break
            if t != ct and h >= tgt:
                out = (t, max(tgt, o), 'target'); break
        if out is None:
            px = io.price_at_or_before(bb, t_end)
            if px is None:
                continue
            out = (t_end, px, 'time')
        qty = fc.lot(d, cfg.lot_mode)
        gross = (out[1] - e) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=out[1] * qty, buy=e * qty, orders=2, qty=qty)
        trades.append(dict(date=d, entry_time=ct, exit_time=out[0], side='long', exit_reason=out[2], symbol=s, qty=qty, orders=2,
                           entry_px=round(e, 2), exit_px=round(out[1], 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                           taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
        free = out[0] + pd.Timedelta(seconds=1)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
