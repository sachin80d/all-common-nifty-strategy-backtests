"""Max-pain gravity, final week — NIFTY near-month futures toward the weekly's max-pain strike.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (10:00) on the session DAYS_BEFORE_EXPIRY (2) sessions before the nearest weekly's
            last session. Max pain = the strike minimising Σ call OI × max(K − s, 0) + put OI × max(s − K, 0)
            over that weekly's stored strikes, OI as of the last 1-min bar before the instant. Gap =
            (max pain − spot) / spot: ≥ GAP_PCT (0.3) % buys 1 future, ≤ −0.3 % sells. Skip if |gap| >
            GAP_MAX_PCT (1.5) % or yesterday's India VIX close ≥ VIX_MAX (14). One trade per weekly.
    Stop  : ATR_STOP (0.75) × 14-day ATR (yesterday's) against entry, futures points.
    Target: spot (the future's parity stand-in: NIFTY spot 1-min) within BAND_PTS (50) of max pain,
            max pain recomputed every minute; exit at the next minute's open.
    Exit  : EXIT_TIME (15:15) on the expiry session.

Validation: only 2 of the source's 20 entries reproduce. On its entry days our max pain (standard
definition, the archive's OI) sits within ~0.1 % of spot (e.g. 2025-10-10: 25,250 vs 25,266), so the
0.3 % gap rarely triggers; the source's max pain is evidently computed from different OI.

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
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'max_pain_gravity_directional_final_week'
    days_before_expiry: int = int(os.environ.get('DAYS_BEFORE_EXPIRY', 2))
    entry_time: str = os.environ.get('ENTRY_TIME', '10:00')
    gap_pct: float = float(os.environ.get('GAP_PCT', 0.3))
    gap_max_pct: float = float(os.environ.get('GAP_MAX_PCT', 1.5))
    vix_max: float = float(os.environ.get('VIX_MAX', 14.0))
    band_pts: float = float(os.environ.get('BAND_PTS', 50))
    atr_stop: float = float(os.environ.get('ATR_STOP', 0.75))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def max_pain_series(day):
    """Max pain per minute (index = bar time, valid from that bar's close)."""
    oi = day.ch.pivot_table(index=day.ch.index, columns='symbol', values='OI').ffill()
    ks = np.array(day.strikes, float)
    ce = oi.reindex(columns=[day.sym(k, 'CE') for k in day.strikes]).fillna(0).values
    pe = oi.reindex(columns=[day.sym(k, 'PE') for k in day.strikes]).fillna(0).values
    # loss at settle s: Σ_K callOI_K·max(s−K,0) + putOI_K·max(K−s,0); the strike s minimising it
    loss = ce @ np.maximum(ks[:, None] - ks[None, :], 0).T + pe @ np.maximum(ks[None, :] - ks[:, None], 0).T
    return pd.Series(ks[np.argmin(loss, axis=1)], index=oi.index)


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    spot = fc.load('NIFTY')
    vix = fc.load('INDIAVIX')
    vixc = vix.groupby(vix.index.date).Close.last()
    dd = ta.daily(f1)
    atr = ta.atr(dd, 14)
    atr.index = atr.index.date
    days = io.sessions(start, end + datetime.timedelta(days=10))
    labels = sorted({l for d in days for l in io.lx()[d][:1]})
    trades = []
    for lab in labels:
        xd = io.last_session(lab)
        if xd not in days:
            continue
        i = days.index(xd) - cfg.days_before_expiry
        if i < 0 or not start <= days[i] <= end:
            continue
        d = days[i]
        pv = vixc[vixc.index < d]
        if not len(pv) or pv.iloc[-1] >= cfg.vix_max:
            continue
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        day = io.Day(d, label=lab)
        if not day.ok or 'OI' not in day.ch:
            continue
        mp = max_pain_series(day)
        m0 = mp[mp.index < ts]
        sp0 = spot[spot.index < ts]
        if m0.empty or sp0.empty:
            continue
        S = float(sp0.Close.iloc[-1])
        gap = (m0.iloc[-1] - S) / S * 100
        if abs(gap) > cfg.gap_max_pct or abs(gap) < cfg.gap_pct:
            continue
        side = 1 if gap > 0 else -1
        ep, et = fc.price_at(f1, ts)
        if ep is None:
            continue
        stop = ep - side * cfg.atr_stop * atr[[x for x in atr.index if x < d][-1]]
        out = None
        for x in days[i: days.index(xd) + 1]:
            g = f1[(f1.index.date == x) & (f1.index >= et) & (f1.index < pd.Timestamp(f'{x} {cfg.exit_time}'))]
            mpx = mp if x == d else max_pain_series(io.Day(x, label=lab))
            sx = spot[spot.index.date == x].Close
            for t, o, h, l in zip(g.index, g.Open, g.High, g.Low):
                if (l <= stop) if side > 0 else (h >= stop):
                    out = (t, min(stop, o) if side > 0 else max(stop, o), 'ATR stop'); break
                m = mpx[mpx.index <= t]
                if len(m) and t in sx.index and abs(sx[t] - m.iloc[-1]) <= cfg.band_pts:
                    px, tt = fc.price_at(f1, t + pd.Timedelta(minutes=1))
                    out = (tt, px, 'reached max pain'); break
            if out:
                break
        if out is None:
            px, tt = fc.price_at(f1, pd.Timestamp(f'{xd} {cfg.exit_time}'))
            out = (tt, px, 'expiry exit')
        trades.append(fc.trade_row(CHARGES, et, out[0], side, ep, out[1], out[2], fc.lot(d, cfg.lot_mode), max_pain=float(m0.iloc[-1])))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
