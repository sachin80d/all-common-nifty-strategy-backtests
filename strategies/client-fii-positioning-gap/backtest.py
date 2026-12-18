"""Client vs FII index-futures positioning divergence (participant OI) — NIFTY near-month futures, positional.

Rules (defaults in strategy.json): per published session, client L/S = client index-futures long / short contracts,
FII L/S likewise. SHORT when client L/S ≥ CLIENT_HI (2.5) and FII L/S ≤ FII_LO (0.4); LONG when client L/S ≤ CLIENT_LO (0.6) and FII
L/S ≥ FII_HI (1.5); the condition must hold on CONFIRM_DAYS (3) consecutive published sessions ending with the previous session (a row with
a zero count breaks the streak). Entry ENTRY_TIME (09:20), 1 lot, one position at a time, none on a futures expiry day. Stop ATR_MULT
(1.5) × daily ATR(ATR_N 14) as of the previous close. Exit: the condition no longer holds on the newest published session (checked at
09:20), or EXIT_TIME (15:15) on the contract's expiry day.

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

import nse_participant_oi as npo              # noqa: E402


@dataclass
class Config:
    name: str = 'participant_net_futures_client_vs_fii_divergence'
    client_hi: float = float(os.environ.get('CLIENT_HI', 2.5))
    fii_lo: float = float(os.environ.get('FII_LO', 0.4))
    client_lo: float = float(os.environ.get('CLIENT_LO', 0.6))
    fii_hi: float = float(os.environ.get('FII_HI', 1.5))
    confirm_days: int = int(os.environ.get('CONFIRM_DAYS', 3))
    atr_n: int = int(os.environ.get('ATR_N', 14))
    atr_mult: float = float(os.environ.get('ATR_MULT', 1.5))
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
    p['date'] = pd.to_datetime(p.date).dt.date
    c = p[p.client_type == 'Client'].set_index('date').sort_index()
    f = p[p.client_type == 'FII'].set_index('date').sort_index()
    ok = (c.future_index_long > 0) & (c.future_index_short > 0) & (f.future_index_long > 0) & (f.future_index_short > 0)
    cls, fls = c.future_index_long / c.future_index_short, f.future_index_long / f.future_index_short
    cond = pd.Series(np.where(~ok, 0, np.where((cls >= cfg.client_hi) & (fls <= cfg.fii_lo), -1,
                                               np.where((cls <= cfg.client_lo) & (fls >= cfg.fii_hi), 1, 0))), index=c.index)
    pub = list(cond.index)
    rolls = sorted(fc.f1_roll_days())
    days = sorted(set(m1.index.date))
    by_day = {k: g for k, g in m1.groupby(m1.index.date)}

    def signal(d):
        q = [x for x in pub if x < d]
        if len(q) < cfg.confirm_days:
            return 0
        v = cond[q[-cfg.confirm_days:]]
        return int(v.iloc[0]) if (v == v.iloc[0]).all() else 0

    def newest(d):
        q = [x for x in pub if x < d]
        return int(cond[q[-1]]) if q else 0

    trades, k = [], 0
    while k < len(days):
        d = days[k]
        if d < start or d > end or d in rolls:
            k += 1; continue
        side = signal(d)
        if not side:
            k += 1; continue
        ep, et = fc.price_at(by_day[d], pd.Timestamp(f'{d} {cfg.entry_time}'))
        if ep is None:
            k += 1; continue
        stop = ep - side * cfg.atr_mult * atr[[x for x in atr.index if x < d][-1]]
        series_end = next((r for r in rolls if r >= d), None)
        if series_end is None:
            break
        out = None
        for j in range(k, days.index(series_end) + 1):
            x = days[j]
            t_chk = pd.Timestamp(f'{x} {cfg.entry_time}')
            if x > d and newest(x) != side:
                g = by_day[x][(by_day[x].index < t_chk)]
                hit = g[(g.Low <= stop) if side > 0 else (g.High >= stop)]
                if hit.empty:
                    xp, xt = fc.price_at(by_day[x], t_chk)
                    out = (xt, xp, 'divergence gone', j); break
            g = by_day[x]
            g = g[(g.index >= et) & (g.index < pd.Timestamp(f'{x} {cfg.exit_time}'))]
            hit = g[(g.Low <= stop) if side > 0 else (g.High >= stop)]
            if len(hit):
                o = float(hit.Open.iloc[0])
                out = (hit.index[0], min(stop, o) if side > 0 else max(stop, o), 'ATR stop', j); break
        if out is None:
            xp, xt = fc.price_at(by_day[series_end], pd.Timestamp(f'{series_end} {cfg.exit_time}'))
            out = (xt, xp, 'series expiry', days.index(series_end))
        trades.append(fc.trade_row(CHARGES, et, out[0], side, ep, out[1], out[2], fc.lot(d, cfg.lot_mode)))
        k = out[3] + 1 if out[0].date() > d else k + 1
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
