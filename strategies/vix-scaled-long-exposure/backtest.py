"""VIX-percentile exposure allocation — long NIFTY futures, 4 / 3 / 2 / 1 lots by VIX regime.

Rules (defaults in strategy.json):
    Regime: VIX percentile = share of all India VIX closes so far (PCT_WINDOW 0 = whole history, ≥
            WARMUP_DAYS 252) at or below that close: < BAND_LOW (25) → EXPOSURE_LOW (100 %), < BAND_MID
            (75) → 75 %, < BAND_HIGH (95) → 50 %, else 25 %; lots = MAX_LOTS (4) × exposure, rounded.
    Trade : on the first session of the run and on each REBALANCE (weekly: first session of a week) at
            REBALANCE_TIME (09:20), from the previous close's percentile, buy / sell lots to the target;
            lots cut last-in first-out ("rebalance").
    Roll  : held through expiries on the back-adjusted rolled future (fut_common.run_schedule carry=True,
            2 more orders per lot block per roll) — the source rolls at 15:15 into the next month.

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
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'vix_percentile_exposure_allocation'
    max_lots: int = int(os.environ.get('MAX_LOTS', 4))
    band_low: float = float(os.environ.get('BAND_LOW', 25.0))
    band_mid: float = float(os.environ.get('BAND_MID', 75.0))
    band_high: float = float(os.environ.get('BAND_HIGH', 95.0))
    exposure_low: float = float(os.environ.get('EXPOSURE_LOW', 100))
    exposure_mid: float = float(os.environ.get('EXPOSURE_MID', 75))
    exposure_high: float = float(os.environ.get('EXPOSURE_HIGH', 50))
    exposure_top: float = float(os.environ.get('EXPOSURE_TOP', 25))
    pct_window: int = int(os.environ.get('PCT_WINDOW', 0))
    warmup_days: int = int(os.environ.get('WARMUP_DAYS', 252))
    rebalance: str = os.environ.get('REBALANCE', 'weekly')
    rebalance_time: str = os.environ.get('REBALANCE_TIME', '09:20')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1, _ = fc.load_adjusted()
    m1 = m1[(m1.index.date >= start) & (m1.index.date <= end)]
    vix = fc.load('INDIAVIX')
    vc = vix.groupby(vix.index.date).Close.last()
    vals = vc.values
    pct = pd.Series([100 * np.mean((vals[max(0, i + 1 - cfg.pct_window) if cfg.pct_window else 0: i + 1]) <= vals[i]) if i + 1 >= cfg.warmup_days else np.nan
                     for i in range(len(vals))], index=vc.index)
    days = sorted(set(m1.index.date))
    sched, cur = [], 0
    for k, d in enumerate(days):
        reb = k == 0 or (cfg.rebalance == 'daily') or (cfg.rebalance == 'weekly' and d.isocalendar()[1] != days[k - 1].isocalendar()[1]) \
            or (cfg.rebalance == 'monthly' and d.month != days[k - 1].month)
        if not reb:
            continue
        p = pct[pct.index < d]
        if p.empty or not np.isfinite(p.iloc[-1]):
            continue
        v = p.iloc[-1]
        ex = cfg.exposure_low if v < cfg.band_low else cfg.exposure_mid if v < cfg.band_mid else cfg.exposure_high if v < cfg.band_high else cfg.exposure_top
        n = int(round(cfg.max_lots * ex / 100))
        if n != cur:
            sched.append((pd.Timestamp(f'{d} {cfg.rebalance_time}'), n, 'rebalance'))
            cur = n
    return fc.run_schedule(m1, sched, CHARGES, cfg.lot_mode, carry=True)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
