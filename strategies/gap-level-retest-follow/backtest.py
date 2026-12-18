"""Gap-follow: re-cross of yesterday's high / low on gap days — NIFTY near-month futures, intraday (ENTRY_MODE retest).

Rules (defaults in strategy.json): gap up = open above yesterday's high, gap down = below its low (NIFTY_F1). Gap up:
after a BAR_MINUTES (5) bar closes at / below yesterday's high, the next bar closing above it buys at the next trade; gap down mirrors.
Signal bars up to LAST_ENTRY (14:30); one trade a day. Stop SL_PCT (0.3) %, target TGT_PCT (1) % (fut_common.exit_scan); EXIT_TIME 15:15.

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
    name: str = 'gap_follow_pdhl_cross'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    tgt_pct: float = float(os.environ.get('TGT_PCT', 1.0))
    sl_pct: float = float(os.environ.get('SL_PCT', 0.3))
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
        side = 1 if o > H else -1 if o < L else 0
        if not side:
            continue
        lvl = H if side > 0 else L
        b = fc.session_bars(g, cfg.bar_minutes)
        b = b[b.close_ts <= pd.Timestamp(f'{d} {cfg.last_entry}')]
        back, sig = False, None
        for _, r in b.iterrows():
            if (r.Close <= lvl) if side > 0 else (r.Close >= lvl):
                back = True
            elif back:
                sig = r.close_ts; break
        if sig is None:
            continue
        ep, et = fc.price_at(g, sig)
        if ep is None:
            continue
        xt, xp, why = fc.exit_scan(g, et, side, ep * (1 - side * cfg.sl_pct / 100), ep * (1 + side * cfg.tgt_pct / 100),
                                   pd.Timestamp(f'{d} {cfg.exit_time}'), f'stop {cfg.sl_pct:g}%', f'target {cfg.tgt_pct:g}%', f'time {cfg.exit_time}')
        trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
