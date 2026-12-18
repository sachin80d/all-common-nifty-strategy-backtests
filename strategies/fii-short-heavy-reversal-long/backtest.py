"""FII index-futures long/short ratio extreme — NIFTY near-month futures, one trade per series.

Rules (defaults in strategy.json):
    Signal: NSE participant-wise OI of the previous session (nse_participant_oi): FII index-futures
            long / short contracts. MODE ratio: on the first session of a new monthly series, L/S below
            LS_THRESHOLD (0.15) → LONG. long_pct: long % < LONG_PCT_LOW (20) → LONG, > LONG_PCT_HIGH (80)
            → SHORT. weekly_shift: any session, FII net (long − short) changed ≥ WEEKLY_SHIFT_CONTRACTS
            over the last WEEKLY_HOLD_SESSIONS (5) published sessions → with the change.
    Entry : ENTRY_TIME (09:20), 1 near-month future; one trade at a time; never on an expiry day.
    Stop  : ATR_MULT (1.5) × ATR(ATR_N 14) daily points from entry (fill at it or the worse open).
    Exit  : EXIT_TIME (15:15) on the series' expiry day; weekly_shift also the 5th session after entry.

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
import nse_participant_oi as npo              # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'fii_index_futures_long_short_ratio_extreme'
    mode: str = os.environ.get('MODE', 'ratio')
    ls_threshold: float = float(os.environ.get('LS_THRESHOLD', 0.15))
    long_pct_low: float = float(os.environ.get('LONG_PCT_LOW', 20.0))
    long_pct_high: float = float(os.environ.get('LONG_PCT_HIGH', 80.0))
    weekly_shift_contracts: float = float(os.environ.get('WEEKLY_SHIFT_CONTRACTS', 50000))
    weekly_hold_sessions: int = int(os.environ.get('WEEKLY_HOLD_SESSIONS', 5))
    atr_n: int = int(os.environ.get('ATR_N', 14))
    atr_mult: float = float(os.environ.get('ATR_MULT', 1.5))
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=40)) & (m1.index.date <= end + datetime.timedelta(days=40))]
    dd = ta.daily(m1)
    atr = ta.atr(dd, cfg.atr_n)
    atr.index = atr.index.date
    p = npo.load()
    f = p[p.client_type == 'FII'].set_index('date').sort_index()
    f.index = pd.to_datetime(f.index).date
    ls = f.future_index_long / f.future_index_short
    lp = 100 * f.future_index_long / (f.future_index_long + f.future_index_short)
    net = f.future_index_long - f.future_index_short
    rolls = sorted(fc.f1_roll_days())
    days = sorted(set(m1.index.date))
    by_day = {k: g for k, g in m1.groupby(m1.index.date)}
    trades, free = [], start
    for k, d in enumerate(days):
        if d < max(start, free) or d > end or d in rolls:
            continue
        prev = [x for x in f.index if x < d]
        if not prev:
            continue
        q = prev[-1]
        first_of_series = k > 0 and days[k - 1] in rolls
        side = 0
        if cfg.mode == 'ratio' and first_of_series and ls[q] < cfg.ls_threshold:
            side = 1
        elif cfg.mode == 'long_pct' and first_of_series:
            side = 1 if lp[q] < cfg.long_pct_low else -1 if lp[q] > cfg.long_pct_high else 0
        elif cfg.mode == 'weekly_shift':
            i = list(f.index).index(q)
            if i >= cfg.weekly_hold_sessions:
                ch = net.iloc[i] - net.iloc[i - cfg.weekly_hold_sessions]
                side = 1 if ch >= cfg.weekly_shift_contracts else -1 if ch <= -cfg.weekly_shift_contracts else 0
        if not side:
            continue
        ep, et = fc.price_at(by_day[d], pd.Timestamp(f'{d} {cfg.entry_time}'))
        prev_atr = atr[[x for x in atr.index if x < d][-1]]
        stop = ep - side * cfg.atr_mult * prev_atr
        series_end = next((r for r in rolls if r >= d), None)
        if series_end is None:
            break
        last = series_end
        if cfg.mode == 'weekly_shift':
            last = min(last, days[min(k + cfg.weekly_hold_sessions, len(days) - 1)])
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
            out = (xt, xp, 'series expiry' if last == series_end else f'{cfg.weekly_hold_sessions}-session exit')
        trades.append(fc.trade_row(CHARGES, et, out[0], side, ep, out[1], out[2], fc.lot(d, cfg.lot_mode), ls=round(ls[q], 3)))
        free = out[0].date() + datetime.timedelta(days=1)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
