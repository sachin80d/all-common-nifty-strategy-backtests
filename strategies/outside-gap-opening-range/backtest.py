"""Full-gap day opening-range breakout — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json): only when the open is above yesterday's high or below its low (NIFTY_F1). Range =
the first OR_MINUTES (15). After it, the first BAR_MINUTES (5) bar closing above the range high buys at the next trade, below the low
sells; up to LAST_ENTRY (14:30); one trade a day. Stop: long — yesterday's low, short — yesterday's high, never more than MAX_STOP_PCT (1)
% from entry. Target: range high × (1 + TGT_PCT 2.5 %) (long) / range low × (1 − 2.5 %). EXIT_TIME 15:15.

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


@dataclass
class Config:
    name: str = 'full_gap_opening_range_breakout'
    or_minutes: int = int(os.environ.get('OR_MINUTES', 15))
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    tgt_pct: float = float(os.environ.get('TGT_PCT', 2.5))
    max_stop_pct: float = float(os.environ.get('MAX_STOP_PCT', 1.0))
    last_entry: str = os.environ.get('LAST_ENTRY', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=7)) & (m1.index.date <= end)]
    dd = ta.daily(m1)
    dd.index = dd.index.date
    trades = []
    for d, g in m1[m1.index.date >= start].groupby(m1[m1.index.date >= start].index.date):
        prev = dd[dd.index < d]
        if prev.empty:
            continue
        H, L = prev.High.iloc[-1], prev.Low.iloc[-1]
        o = float(g.Open.iloc[0])
        if L <= o <= H:
            continue
        t_or = pd.Timestamp(f'{d} 09:15') + pd.Timedelta(minutes=cfg.or_minutes)
        r = g[g.index < t_or]
        hi, lo = r.High.max(), r.Low.min()
        b = fc.session_bars(g, cfg.bar_minutes)
        b = b[(b.close_ts > t_or) & (b.close_ts <= pd.Timestamp(f'{d} {cfg.last_entry}'))]
        sig = next(((x.close_ts, 1) for _, x in b.iterrows() if x.Close > hi), None)
        sg2 = next(((x.close_ts, -1) for _, x in b.iterrows() if x.Close < lo), None)
        if sg2 and (sig is None or sg2[0] < sig[0]):
            sig = sg2
        if sig is None:
            continue
        ct, side = sig
        ep, et = fc.price_at(g, ct)
        if ep is None:
            continue
        stop = L if side > 0 else H
        cap = ep * (1 - side * cfg.max_stop_pct / 100)
        stop = max(stop, cap) if side > 0 else min(stop, cap)
        tgt = hi * (1 + cfg.tgt_pct / 100) if side > 0 else lo * (1 - cfg.tgt_pct / 100)
        if (ep - stop) * side <= 0:
            continue
        xt, xp, why = fc.exit_scan(g, et, side, stop, tgt, pd.Timestamp(f'{d} {cfg.exit_time}'), 'stop (prev day H/L, capped)',
                                   f'target {cfg.tgt_pct:g}%', f'time {cfg.exit_time}')
        trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
