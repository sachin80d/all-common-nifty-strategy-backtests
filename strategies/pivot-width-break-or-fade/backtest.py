"""Narrow-CPR breakout / wide-CPR fade — NIFTY near-month futures, one trade a day.

Rules (defaults in strategy.json):
    Levels : from the previous session's futures H/L/C: P = (H+L+C)/3, BC = (H+L)/2,
             TC = 2P - BC; top = max(TC, BC), bottom = min(TC, BC); width = (top-bottom)/P.
             Its percentile rank among the previous RANK_DAYS (20) widths: <= NARROW_RANK
             (20) → narrow day, >= WIDE_RANK (80) → wide day, else no trade.
    Narrow : first BAR_MINUTES (5) bar closing above top → buy; below bottom → sell. Stop =
             the opposite edge, target = entry ± RR (2) × risk.
    Wide   : a bar whose high reaches top but closes back below it (and above P) → sell; low
             reaches bottom, closes back above it (and below P) → buy. Stop FADE_STOP_PCT
             (0.2) % beyond the touched edge, target = P.
    Both   : fill at the next tick after the signal bar closes; signals from bars closing by
             ENTRY_UNTIL (14:30); skip if the fill is already through the stop or target;
             square off at EXIT_TIME (15:15).

Execution on 1-minute bars: stops fill at the level or the bar's open if it gapped through;
targets at the level (or the open if it gapped beyond); a bar touching both is a stop.

    python backtest.py 2021-10-01 2026-09-30
"""
import argparse
import datetime
import json
import os
import sys
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'narrow_cpr_breakout_wide_cpr_fade'
    rank_days: int = int(os.environ.get('RANK_DAYS', 20))
    narrow_rank: float = float(os.environ.get('NARROW_RANK', 20))
    wide_rank: float = float(os.environ.get('WIDE_RANK', 80))
    rr: float = float(os.environ.get('RR', 2.0))
    fade_stop_pct: float = float(os.environ.get('FADE_STOP_PCT', 0.2))
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    entry_until: str = os.environ.get('ENTRY_UNTIL', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def cpr_levels(m1, cfg):
    d = m1.groupby(m1.index.date).agg(H=('High', 'max'), L=('Low', 'min'), C=('Close', 'last'))
    P = (d.H + d.L + d.C) / 3
    BC = (d.H + d.L) / 2
    TC = 2 * P - BC
    lv = pd.DataFrame({'P': P, 'top': np.maximum(TC, BC), 'bottom': np.minimum(TC, BC)})
    lv['width'] = (lv.top - lv.bottom) / lv.P
    prior = [lv.width.shift(i) for i in range(1, cfg.rank_days + 1)]
    lv['rank'] = 100 * sum((p < lv.width).astype(float) for p in prior) / cfg.rank_days
    lv.loc[lv.width.shift(cfg.rank_days).isna(), 'rank'] = np.nan
    return lv.shift(1)                        # levels for day D come from day D-1


def manage(day, ets, side, entry, stop, target, t_exit):
    for ts, r in day[(day.index > ets) & (day.index < t_exit)].iterrows():
        if (side > 0 and r.Low <= stop) or (side < 0 and r.High >= stop):
            return (min(stop, r.Open) if side > 0 else max(stop, r.Open)), ts, 'stop'
        if (side > 0 and r.High >= target) or (side < 0 and r.Low <= target):
            return (max(target, r.Open) if side > 0 else min(target, r.Open)), ts, 'target'
    px, at = fc.price_at(day, t_exit)
    return (px, at, None) if px is not None else (float(day.Close.iloc[-1]), day.index[-1], None)


def run_day(day, b5, lv, cfg):
    d = day.index[0].date()
    if pd.isna(lv['rank']):
        return None
    regime = 'narrow' if lv['rank'] <= cfg.narrow_rank else 'wide' if lv['rank'] >= cfg.wide_rank else None
    if regime is None:
        return None
    top, bot, P = lv.top, lv.bottom, lv.P
    t_until = pd.Timestamp(f'{d} {cfg.entry_until}')
    t_exit = pd.Timestamp(f'{d} {cfg.exit_time}')
    for _, r in b5[b5.close_ts <= t_until].iterrows():
        side = None
        if regime == 'narrow':
            if r.Close > top:
                side, stop = 1, bot
            elif r.Close < bot:
                side, stop = -1, top
        else:
            if r.High >= top and P < r.Close < top:
                side, stop, target = -1, top * (1 + cfg.fade_stop_pct / 100), P
            elif r.Low <= bot and bot < r.Close < P:
                side, stop, target = 1, bot * (1 - cfg.fade_stop_pct / 100), P
        if side is None:
            continue
        entry, ets = fc.price_at(day, r.close_ts)
        if entry is None:
            return None
        if regime == 'narrow':
            target = entry + cfg.rr * (entry - stop)
        if (entry - stop) * side <= 0 or (target - entry) * side <= 0:
            return None                       # already through the stop or the target
        px, xts, why = manage(day, ets, side, entry, stop, target, t_exit)
        return fc.trade_row(CHARGES, ets, xts, side, entry, px, why or f'time {cfg.exit_time}',
                            fc.lot(d, cfg.lot_mode), regime=regime, cpr_rank=lv['rank'], top=round(top, 2),
                            bottom=round(bot, 2), pivot=round(P, 2), stop=round(stop, 2), target=round(target, 2))
    return None


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[m1.index.date <= end]
    lvls = cpr_levels(m1, cfg)
    m1 = m1[m1.index.date >= start]
    b5 = fc.session_bars(m1, cfg.bar_minutes)
    trades = []
    for d, day in m1.groupby(m1.index.date):
        t = run_day(day, b5[b5.index.date == d], lvls.loc[d], cfg)
        if t:
            trades.append(t)
    return pd.DataFrame(trades)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('start', nargs='?', default='2021-10-01')
    ap.add_argument('end', nargs='?', default='2026-09-30')
    a = ap.parse_args()
    cfg = Config()
    print(f'{cfg.name}: {asdict(cfg)}')
    out_dir = os.path.join(HERE, 'trade_logs')
    start, end = datetime.date.fromisoformat(a.start), datetime.date.fromisoformat(a.end)
    fc.report(run_period(cfg, start, end), cfg.name, start, end, out_dir, run_tag=cfg.run_tag)


if __name__ == '__main__':
    main()
