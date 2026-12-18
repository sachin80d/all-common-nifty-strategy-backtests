"""Rollover % and roll cost → next series' direction — NIFTY near-month futures.

Rules (defaults in strategy.json):
    Measure: at the close of each monthly futures expiry day (MEASURE_DAYS_BEFORE 0), from the NSE
            bhavcopy: rollover % = later months' futures OI / all months' × 100; roll cost % = (next
            − near) / near × 100, annualised over the days between the two expiries; series return =
            near-month close that day / its close on the series' first session − 1.
    Signal: HIGH rollover = rollover % above the previous AVG_SERIES (3) series' average + HIGH_MARGIN_PTS
            (5). LONG if HIGH, series return > 0 and roll cost above its 3-series average; SHORT if HIGH,
            return < 0 and roll cost below. NEED_ROLL_COST off would drop the roll-cost condition.
    Entry : ENTRY_TIME (09:20) on the new series' first session, 1 near-month future.
    Stop  : ATR_MULT (2) × ATR(ATR_N 14) daily points (fill at it or the worse open).
    Exit  : EXIT_TIME (15:15) on the new contract's expiry day (HOLD_SESSIONS > 0 would cap it).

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
from nse_fo_bhavcopy import load_day          # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'rollover_pct_and_roll_cost_series_direction'
    avg_series: int = int(os.environ.get('AVG_SERIES', 3))
    high_margin_pts: float = float(os.environ.get('HIGH_MARGIN_PTS', 5.0))
    measure_days_before: int = int(os.environ.get('MEASURE_DAYS_BEFORE', 0))
    need_roll_cost: bool = os.environ.get('NEED_ROLL_COST', '1') != '0'
    hold_sessions: int = int(os.environ.get('HOLD_SESSIONS', 0))
    atr_n: int = int(os.environ.get('ATR_N', 14))
    atr_mult: float = float(os.environ.get('ATR_MULT', 2.0))
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def measure(d, first_day):
    b = load_day(d)
    if b is None:
        return None
    f = b[b.kind == 'FUT'].sort_values('expiry')
    if len(f) < 2:
        return None
    near, nxt = f.iloc[0], f.iloc[1]
    b0 = load_day(first_day)
    f0 = b0[(b0.kind == 'FUT') & (b0.expiry == near.expiry)] if b0 is not None else []
    if not len(f0):
        return None
    days = max(1, (nxt.expiry - near.expiry).days)
    return dict(rollover=100 * f.oi.iloc[1:].sum() / f.oi.sum(), roll_cost=(nxt.close - near.close) / near.close * 100 * 365 / days,
                ret=near.close / float(f0.close.iloc[0]) - 1)


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=200)) & (m1.index.date <= end + datetime.timedelta(days=40))]
    dd = ta.daily(m1)
    atr = ta.atr(dd, cfg.atr_n)
    atr.index = atr.index.date
    days = sorted(set(m1.index.date))
    rolls = [r for r in sorted(fc.f1_roll_days()) if days[0] < r <= days[-1]]
    by_day = {k: g for k, g in m1.groupby(m1.index.date)}
    hist, trades = [], []
    for j, r in enumerate(rolls):
        k = days.index(r)
        md = days[k - cfg.measure_days_before]
        first = days[days.index(rolls[j - 1]) + 1] if j > 0 else None
        mv = measure(md, first) if first else None
        if mv is None or k + 1 >= len(days):
            continue
        prev = hist[-cfg.avg_series:]
        hist.append(mv)
        d = days[k + 1]
        if len(prev) < cfg.avg_series or not start <= d <= end:
            continue
        high = mv['rollover'] > np.mean([x['rollover'] for x in prev]) + cfg.high_margin_pts
        rc_avg = np.mean([x['roll_cost'] for x in prev])
        side = 0
        if high and mv['ret'] > 0 and (not cfg.need_roll_cost or mv['roll_cost'] > rc_avg):
            side = 1
        elif high and mv['ret'] < 0 and (not cfg.need_roll_cost or mv['roll_cost'] < rc_avg):
            side = -1
        if not side:
            continue
        ep, et = fc.price_at(by_day[d], pd.Timestamp(f'{d} {cfg.entry_time}'))
        stop = ep - side * cfg.atr_mult * atr[[x for x in atr.index if x < d][-1]]
        last = next((x for x in rolls if x >= d), days[-1])
        if cfg.hold_sessions > 0:
            last = min(last, days[min(k + 1 + cfg.hold_sessions, len(days) - 1)])
        out = None
        for x in [y for y in days if d <= y <= last]:
            g = by_day[x]
            g = g[(g.index >= et) & (g.index < pd.Timestamp(f'{x} {cfg.exit_time}'))]
            hit = g[(g.Low <= stop) if side > 0 else (g.High >= stop)]
            if len(hit):
                o = float(hit.Open.iloc[0])
                out = (hit.index[0], min(stop, o) if side > 0 else max(stop, o), 'ATR stop'); break
        if out is None:
            xp, xt = fc.price_at(by_day[last], pd.Timestamp(f'{last} {cfg.exit_time}'))
            out = (xt, xp, 'series expiry')
        trades.append(fc.trade_row(CHARGES, et, out[0], side, ep, out[1], out[2], fc.lot(d, cfg.lot_mode),
                                   rollover=round(mv['rollover'], 2), roll_cost=round(mv['roll_cost'], 2), series_ret=round(mv['ret'] * 100, 2)))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
