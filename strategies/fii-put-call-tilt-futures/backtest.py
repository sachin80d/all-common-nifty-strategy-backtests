"""FII index-options PCR extreme (participant OI) — NIFTY near-month futures, positional (MODE follow).

Rules (defaults in strategy.json): FII PCR = FII index put LONG / index call LONG contracts from the previous
session's NSE participant-wise OI. PCR ≥ PCR_HI (1.5) → short (follow; contrarian: long); ≤ PCR_LO (0.6) → long. Entry at ENTRY_TIME
(09:20), 1 lot; one position at a time, none on a futures expiry day, none for COOLDOWN_DAYS (5) sessions after the previous exit. Stop
ATR_MULT (1) × daily ATR(ATR_N 14) as of the previous close. Exit: PCR back inside NORMAL_LO..NORMAL_HI (0.8..1.2), checked at 09:20 each
day on the newest row; or EXIT_TIME (15:15) on the HOLD_DAYS (5)-th session after entry; or 15:15 on the contract's expiry day.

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

import nse_participant_oi as npo              # noqa: E402


@dataclass
class Config:
    name: str = 'fii_index_options_pcr_extreme'
    mode: str = os.environ.get('MODE', 'follow')
    pcr_hi: float = float(os.environ.get('PCR_HI', 1.5))
    pcr_lo: float = float(os.environ.get('PCR_LO', 0.6))
    normal_lo: float = float(os.environ.get('NORMAL_LO', 0.8))
    normal_hi: float = float(os.environ.get('NORMAL_HI', 1.2))
    hold_days: int = int(os.environ.get('HOLD_DAYS', 5))
    cooldown_days: int = int(os.environ.get('COOLDOWN_DAYS', 5))
    atr_n: int = int(os.environ.get('ATR_N', 14))
    atr_mult: float = float(os.environ.get('ATR_MULT', 1.0))
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=40)) & (m1.index.date <= end + datetime.timedelta(days=40))]
    atr = ta.atr(ta.daily(m1), cfg.atr_n)
    atr.index = atr.index.date
    p = npo.load()
    f = p[p.client_type == 'FII'].set_index('date').sort_index()
    f.index = pd.to_datetime(f.index).date
    pcr = f.option_index_put_long / f.option_index_call_long
    rolls = sorted(fc.f1_roll_days())
    days = sorted(set(m1.index.date))
    by_day = {k: g for k, g in m1.groupby(m1.index.date)}

    def last_pcr(d):
        q = [x for x in pcr.index if x < d]
        return pcr[q[-1]] if q else None

    trades, k = [], 0
    while k < len(days):
        d = days[k]
        if d < start or d > end or d in rolls:
            k += 1; continue
        v = last_pcr(d)
        side = 0 if v is None else (-1 if v >= cfg.pcr_hi else 1 if v <= cfg.pcr_lo else 0)
        if cfg.mode == 'contrarian':
            side = -side
        if not side:
            k += 1; continue
        ep, et = fc.price_at(by_day[d], pd.Timestamp(f'{d} {cfg.entry_time}'))
        if ep is None:
            k += 1; continue
        stop = ep - side * cfg.atr_mult * atr[[x for x in atr.index if x < d][-1]]
        series_end = next((r for r in rolls if r >= d), None)
        if series_end is None:
            break
        last = min(series_end, days[min(k + cfg.hold_days, len(days) - 1)])
        out = None
        for j in range(k, len(days)):
            x = days[j]
            if x > last:
                break
            if x > d:
                v = last_pcr(x)
                if v is not None and cfg.normal_lo <= v <= cfg.normal_hi:
                    xp, xt = fc.price_at(by_day[x], pd.Timestamp(f'{x} {cfg.entry_time}'))
                    g = by_day[x][by_day[x].index < xt]
                    hit = g[(g.Low <= stop) if side > 0 else (g.High >= stop)]
                    if hit.empty:
                        out = (xt, xp, 'PCR back to normal', j); break
            g = by_day[x]
            g = g[(g.index >= et) & (g.index < pd.Timestamp(f'{x} {cfg.exit_time}'))]
            hit = g[(g.Low <= stop) if side > 0 else (g.High >= stop)]
            if len(hit):
                o = float(hit.Open.iloc[0])
                out = (hit.index[0], min(stop, o) if side > 0 else max(stop, o), 'ATR stop', j); break
        if out is None:
            j = days.index(last)
            xp, xt = fc.price_at(by_day[last], pd.Timestamp(f'{last} {cfg.exit_time}'))
            out = (xt, xp, 'series expiry' if last == series_end else f'{cfg.hold_days}-session exit', j)
        trades.append(fc.trade_row(CHARGES, et, out[0], side, ep, out[1], out[2], fc.lot(d, cfg.lot_mode), pcr=round(last_pcr(d), 3)))
        k = out[3] + 1 + cfg.cooldown_days
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
