"""Excess futures basis over fair carry (z-score) → trend-follow positioning — NIFTY near-month futures, positional (MODE trend).

Rules (defaults in strategy.json): once a day at SIGNAL_TIME (15:15): spot S = the parity forward of the nearest
listed expiry that is not the futures contract's own (closes of the bar ending 15:15) / (1 + (RATE_PCT 5.5 − DIV_YIELD_PCT 1.2) % ×
days/365); fair basis = S × 4.3 % × days to the future's expiry / 365; excess = (F1 open at 15:15 − S) − fair, in bp of S. z = (today −
mean of the previous Z_WINDOW (60) readings) / their st.dev.; z ≥ Z_ENTRY (1) buys, ≤ −1 sells (contrarian flips). Entry at 15:15 on
the signal day (not on a futures expiry day), one position at a time; exit at EXIT_TIME (15:15) of the HOLD_DAYS (5)-th session after
entry. A futures expiry inside the hold closes at its last print ('expiry') and the rest is carried from the next session's first print.
The daily excess basis is cached in data_cache/nifty_excess_basis.csv.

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

CACHE = os.path.join(os.path.dirname(HERE), 'data_cache', 'nifty_excess_basis.csv')


@dataclass
class Config:
    name: str = 'basis_vs_fair_carry_positioning_signal'
    mode: str = os.environ.get('MODE', 'trend')
    z_window: int = int(os.environ.get('Z_WINDOW', 60))
    z_entry: float = float(os.environ.get('Z_ENTRY', 1.0))
    rate_pct: float = float(os.environ.get('RATE_PCT', 5.5))
    div_yield_pct: float = float(os.environ.get('DIV_YIELD_PCT', 1.2))
    signal_time: str = os.environ.get('SIGNAL_TIME', '15:15')
    hold_days: int = int(os.environ.get('HOLD_DAYS', 5))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def excess_on(d, cfg, f1, fut_exp):
    ts = pd.Timestamp(f'{d} {cfg.signal_time}')
    lab = next((l for l in io.labels_from(d) if (io.last_session(l) or l) != fut_exp), None)
    if lab is None:
        return np.nan
    day = io.Day(d, label=lab)
    if not day.ok:
        return np.nan
    fw = day.fwd(ts)
    fp, _ = fc.price_at(f1[f1.index.date == d], ts)
    if fw is None or fp is None:
        return np.nan
    c = (cfg.rate_pct - cfg.div_yield_pct) / 100
    S = fw / (1 + c * max((day.expiry - d).days, 0) / 365)
    fair = S * c * max((fut_exp - d).days, 0) / 365
    return ((fp - S) - fair) / S * 1e4


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    rolls = sorted(fc.f1_roll_days())
    s = pd.read_csv(CACHE, parse_dates=['date']).set_index('date')['excess'] if os.path.exists(CACHE) else pd.Series(dtype=float)
    s.index = pd.to_datetime(s.index).date
    have = set(s.index)
    new = {}
    for d in io.sessions(datetime.date(2021, 8, 2), end):
        fe = next((r for r in rolls if r >= d), None)
        if d not in have and fe is not None:
            new[d] = excess_on(d, cfg, f1, fe)
    if new:
        s = pd.concat([s, pd.Series(new)]).sort_index()
        pd.DataFrame({'date': s.index, 'excess': s.values}).to_csv(CACHE, index=False)
    s = s.dropna()
    z = (s - s.shift().rolling(cfg.z_window).mean()) / s.shift().rolling(cfg.z_window).std()
    m1 = f1[(f1.index.date >= start) & (f1.index.date <= end + datetime.timedelta(days=20))]
    days = sorted(set(m1.index.date))
    by_day = {k: g for k, g in m1.groupby(m1.index.date)}
    rs = set(rolls)
    trades, free = [], start
    for d, v in z.items():
        if d < max(start, free) or d > end or d in rs or not np.isfinite(v) or abs(v) < cfg.z_entry or d not in days:
            continue
        side = 1 if v >= cfg.z_entry else -1
        if cfg.mode == 'contrarian':
            side = -side
        k = days.index(d)
        if k + cfg.hold_days >= len(days):
            break
        x = days[k + cfg.hold_days]
        ep, et = fc.price_at(by_day[d], pd.Timestamp(f'{d} {cfg.signal_time}'))
        rows = fc.hold_rolled(CHARGES, by_day, days, rs, side, et, ep, x, f'hold {cfg.hold_days} sessions', fc.lot(d, cfg.lot_mode))
        xp, xt = fc.price_at(by_day[x], pd.Timestamp(f'{x} {cfg.exit_time}'))
        last = rows[-1]
        rows[-1] = fc.trade_row(CHARGES, last['entry_time'], xt, side, last['entry_px'], xp, last['exit_reason'], last['qty'])
        trades += rows
        free = x + datetime.timedelta(days=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
