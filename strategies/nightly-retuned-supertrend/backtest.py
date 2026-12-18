"""5-min Supertrend flips, (period, multiplier) re-picked every session from the last 30 sessions, daily ADX ≥ 30 gate — NIFTY futures.

Rules (defaults in strategy.json): BAR_MINUTES (5) session-anchored bars of the rolled NIFTY_F1 (unadjusted, as the
source), continuous. Trading rule for a (period, mult): a bar closing ENTRY_FROM..ENTRY_TO (09:20..15:00) that flips the Supertrend opens
that side at the next print (closing / reversing any open side); 15:15 squares off. Before each session every pair in PERIODS × MULTS
(7,10,14,20 × 1,2,3,4) is scored by the points that rule made over the OPT_DAYS (30) previous sessions (≥ 15 needed); the best (ties: the
first listed) trades the session — only when daily ADX(ADX_N 14) as of the previous close is ≥ ADX_MIN (30).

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
import pos_options as po                      # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'supertrend_adx30_bruteforce_daily_reopt'
    periods: str = os.environ.get('PERIODS', '7,10,14,20')
    mults: str = os.environ.get('MULTS', '1,2,3,4')
    opt_days: int = int(os.environ.get('OPT_DAYS', 30))
    adx_n: int = int(os.environ.get('ADX_N', 14))
    adx_min: float = float(os.environ.get('ADX_MIN', 30))
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:20')
    entry_to: str = os.environ.get('ENTRY_TO', '15:00')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def day_trades(cfg, d, idx, b, dirs, m1o, m1i):
    """[(entry_ts, exit_ts, side, entry_px, exit_px, reason)] for one session under one Supertrend direction series."""
    out, pos = [], None
    t_sq = pd.Timestamp(f'{d} {cfg.exit_time}')
    lo, hi = pd.Timestamp(f'{d} {cfg.entry_from}'), pd.Timestamp(f'{d} {cfg.entry_to}')

    def px(ts):
        k = m1i.searchsorted(ts)
        return (float(m1o[k]), m1i[k]) if k < len(m1i) and m1i[k].date() == d else (None, None)

    for i in idx:
        if i == 0 or dirs[i] == dirs[i - 1]:
            continue
        ct = b.close_ts.iloc[i]
        if not (lo <= ct <= hi):
            continue
        p, t = px(ct)
        if p is None:
            continue
        if pos:
            out.append((pos[0], t, pos[1], pos[2], p, 'supertrend flip'))
        pos = (t, int(dirs[i]), p)
    if pos:
        p, t = px(t_sq)
        if p is None:
            k = m1i.searchsorted(pd.Timestamp(f'{d} 15:30')) - 1
            p, t = float(m1o[k]), m1i[k]
        out.append((pos[0], t, pos[1], pos[2], p, 'square-off'))
    return out


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=80)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    dd = ta.daily(m1)
    adx = ta.adx(dd, cfg.adx_n)[0]
    adx.index = adx.index.date
    m1o, m1i = m1.Open.values, m1.index
    pairs = [(int(p), float(k)) for p in cfg.periods.split(',') for k in cfg.mults.split(',')]
    dirs = {pk: ta.supertrend(b, *pk)[0].values for pk in pairs}
    groups = b.groupby(b.index.date).indices
    days = sorted(groups)
    score = {pk: {} for pk in pairs}
    for pk in pairs:
        for d in days:
            score[pk][d] = sum((x[4] - x[3]) * x[2] for x in day_trades(cfg, d, groups[d], b, dirs[pk], m1o, m1i))
    trades = []
    for k, d in enumerate(days):
        if d < start:
            continue
        prev = days[max(0, k - cfg.opt_days):k]
        if len(prev) < cfg.opt_days // 2:
            continue
        pa = adx[adx.index < d]
        if pa.empty or not pa.iloc[-1] >= cfg.adx_min:
            continue
        best = max(pairs, key=lambda pk: (sum(score[pk][x] for x in prev), -pairs.index(pk)))
        for et, xt, side, ep, xp, why in day_trades(cfg, d, groups[d], b, dirs[best], m1o, m1i):
            trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode), pair=f'{best[0]}/{best[1]:g}'))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
