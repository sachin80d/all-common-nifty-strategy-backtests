"""ITM-vs-OTM open-interest imbalance across expiries → long NIFTY futures regime.

Rules (defaults in strategy.json): daily at SCAN_TIME (15:20), for each of the nearest N_EXPIRIES (4) expiries with a
chain (the options lake stores two, so two, weights re-normalised): ATM row i = the strike nearest that expiry's parity forward; ITM diff
= call OI rows i−ROWS..i (5) − put OI rows i..i+5; OTM diff = call OI rows i..i+5 − put OI rows i−5..i; diff = ITM − OTM. Weighted 4, 3,
2, 1 (nearest first) and divided by the weighted total OI of those rows → score in −1..+1. Score > THRESHOLD (0.1) → long regime: buy 1
lot of NIFTY_F1 at EXEC_TIME (09:16) the next session; score < −0.1 AND the weighted ATM call and put premiums both < PREMIUM_CAP_PCT (0.8)
% of the future → flat: sell at 09:16 the next session. No stop / target. On the futures expiry day the long closes at ROLL_TIME (15:15)
and is re-bought at the next session's first print (fut_common.run_schedule). The daily score is cached in data_cache/oi_imbalance_score.csv.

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
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)

CACHE = os.path.join(os.path.dirname(HERE), 'data_cache', 'oi_imbalance_score.csv')


@dataclass
class Config:
    name: str = 'itm_otm_oi_imbalance_weighted_expiries'
    scan_time: str = os.environ.get('SCAN_TIME', '15:20')
    exec_time: str = os.environ.get('EXEC_TIME', '09:16')
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    n_expiries: int = int(os.environ.get('N_EXPIRIES', 4))
    rows: int = int(os.environ.get('ROWS', 5))
    threshold: float = float(os.environ.get('THRESHOLD', 0.1))
    premium_cap_pct: float = float(os.environ.get('PREMIUM_CAP_PCT', 0.8))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def score_on(d, cfg, fpx):
    ts = pd.Timestamp(f'{d} {cfg.scan_time}')
    tb = ts - pd.Timedelta(minutes=1)
    num = den = wc = wp = wsum = 0.0
    for w, lab in zip(range(cfg.n_expiries, 0, -1), io.labels_from(d)[:cfg.n_expiries]):
        day = io.Day(d, label=lab)
        if not day.ok or 'OI' not in day.ch:
            continue
        F = day.fwd(ts)
        at = day.ch[day.ch.index == tb]
        if F is None or at.empty:
            continue
        oi = dict(zip(at.symbol, at.OI.astype(float)))
        ks = day.strikes
        i = int(np.argmin([abs(k - F) for k in ks]))
        c = lambda a, b_: sum(oi.get(day.sym(k, 'CE'), 0.0) for k in ks[max(0, a):b_ + 1])
        p = lambda a, b_: sum(oi.get(day.sym(k, 'PE'), 0.0) for k in ks[max(0, a):b_ + 1])
        r = cfg.rows
        diff = (c(i - r, i) - p(i, i + r)) - (c(i, i + r) - p(i - r, i))
        tot = c(i - r, i + r) + p(i - r, i + r)
        if tot <= 0:
            continue
        num += w * diff; den += w * tot
        cp, pp = day.close.loc[tb].get(day.sym(ks[i], 'CE'), np.nan), day.close.loc[tb].get(day.sym(ks[i], 'PE'), np.nan)
        if np.isfinite(cp) and np.isfinite(pp):
            wc += w * cp; wp += w * pp; wsum += w
    if den <= 0 or wsum <= 0 or fpx is None:
        return np.nan, np.nan, np.nan
    return num / den, 100 * wc / wsum / fpx, 100 * wp / wsum / fpx


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    s = pd.read_csv(CACHE, parse_dates=['date']).set_index('date') if os.path.exists(CACHE) else pd.DataFrame(columns=['score', 'ce_pct', 'pe_pct'])
    s.index = pd.to_datetime(s.index).date
    new = {}
    for d in io.sessions(start, end):
        if d in set(s.index):
            continue
        fp, _ = fc.price_at(f1[f1.index.date == d], pd.Timestamp(f'{d} {cfg.scan_time}'))
        new[d] = score_on(d, cfg, fp)
    if new:
        s = pd.concat([s, pd.DataFrame.from_dict(new, orient='index', columns=['score', 'ce_pct', 'pe_pct'])]).sort_index()
        s.rename_axis('date').reset_index().to_csv(CACHE, index=False)
    m1 = f1[(f1.index.date >= start) & (f1.index.date <= end)]
    days = sorted(set(m1.index.date))
    sched, pos = [], 0
    for k, d in enumerate(days[:-1]):
        if d not in s.index or not np.isfinite(s.at[d, 'score']):
            continue
        sc, ce, pe = s.at[d, 'score'], s.at[d, 'ce_pct'], s.at[d, 'pe_pct']
        t = pd.Timestamp(f'{days[k + 1]} {cfg.exec_time}')
        if not pos and sc > cfg.threshold:
            sched.append((t, 1, 'entry')); pos = 1
        elif pos and sc < -cfg.threshold and ce < cfg.premium_cap_pct and pe < cfg.premium_cap_pct:
            sched.append((t, 0, 'OI flat signal')); pos = 0
    return fc.run_schedule(m1, sched, CHARGES, cfg.lot_mode, cfg.roll_time)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
