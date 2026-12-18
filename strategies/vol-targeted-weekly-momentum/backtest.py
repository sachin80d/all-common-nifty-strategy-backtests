"""Time-series momentum, weekly rebalanced and volatility-targeted — NIFTY near-month futures, positional.

Rules (defaults in strategy.json): daily returns of the rolled near-month future — close over previous close,
except on a new contract's first session, where its own open-to-close is used; compounded into an index. Weekly closes =
each ISO week's last session. At each week's first session: momentum = the return over LOOKBACK_WEEKS (52) weeks ending at the close
SKIP_WEEKS (1) week before the latest completed week (that week is skipped); > 0 long, < 0 short. Lots = round(BASE_LOTS (2) × TARGET_VOL_PCT (15) % /
realised vol (annualised, last VOL_DAYS 60 daily returns)), 0..MAX_LOTS (6). At REBALANCE_TIME (09:20) the book moves to the signed lots
(lot blocks; fut_common.run_schedule). On the futures expiry day every lot closes at ROLL_TIME (15:15) and re-opens at the next session's
first trade (no NIFTY_F2 1-min before Aug 2026). NIFTY_F1 1-min starts 2021-05-31, so the first signal needs 53 weeks of it (≈ Jun 2022).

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


@dataclass
class Config:
    name: str = 'tsmom_indian_equity_futures_weekly'
    lookback_weeks: int = int(os.environ.get('LOOKBACK_WEEKS', 52))
    skip_weeks: int = int(os.environ.get('SKIP_WEEKS', 1))
    target_vol_pct: float = float(os.environ.get('TARGET_VOL_PCT', 15.0))
    vol_days: int = int(os.environ.get('VOL_DAYS', 60))
    base_lots: int = int(os.environ.get('BASE_LOTS', 2))
    max_lots: int = int(os.environ.get('MAX_LOTS', 6))
    rebalance_time: str = os.environ.get('REBALANCE_TIME', '09:20')
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    raw = f1[(f1.index.date >= start) & (f1.index.date <= end)]
    rolls = set(fc.f1_roll_days())
    do, dcl = f1.groupby(f1.index.date).Open.first(), f1.groupby(f1.index.date).Close.last()
    dr = dcl.pct_change()
    first = [d for i, d in enumerate(dcl.index) if i > 0 and dcl.index[i - 1] in rolls]
    dr[first] = dcl[first] / do[first] - 1            # a new contract's first session: its own open-to-close
    dc = (1 + dr.fillna(0)).cumprod()
    wk = pd.Series([d.isocalendar()[:2] for d in dc.index], index=dc.index)
    wclose = dc.groupby(wk.values).last()
    weeks = list(wclose.index)
    sched = []
    for d in sorted(set(raw.index.date)):
        w = d.isocalendar()[:2]
        prev = [x for x in dc.index if x < d]
        if not prev or prev[-1].isocalendar()[:2] == w or w not in weeks:
            continue                                      # not the week's first session
        k = weeks.index(w)
        a, b_ = k - 1 - cfg.skip_weeks, k - 1 - cfg.skip_weeks - cfg.lookback_weeks
        if b_ < 0:
            continue
        mom = wclose.iloc[a] / wclose.iloc[b_] - 1
        r = dr[dr.index < d].dropna().iloc[-cfg.vol_days:]
        if len(r) < cfg.vol_days:
            continue
        vol = r.std() * np.sqrt(252) * 100
        lots = int(np.clip(round(cfg.base_lots * cfg.target_vol_pct / vol), 0, cfg.max_lots))
        sched.append((pd.Timestamp(f'{d} {cfg.rebalance_time}'), int(np.sign(mom)) * lots, 'rebalance'))
    return fc.run_schedule(raw, sched, CHARGES, cfg.lot_mode, cfg.roll_time)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
