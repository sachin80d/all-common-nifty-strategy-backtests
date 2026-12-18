"""Open drive + breakout beyond the last five 30-min bars by their full range — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json): 30-min bars of NIFTY_F1 from 09:15. The first bar is an UP drive when it opens
within OPEN_NEAR_PCT (10) % of its range from its low, closes in the top CLOSE_IN_PCT (20) % and its range ≥ ATR_MULT (0.5) × the average
30-min bar range of the previous ATR_DAYS (20) sessions; DOWN mirrors; no drive, no trade. From 09:45 to ENTRY_CUTOFF (14:30), each minute,
with H / L the high / low of the LOOKBACK_BARS (5) completed bars before the current one (reaching into the previous session): an up drive
buys when the minute's high ≥ H + BREAKOUT_MULT (1) × (H − L) (filled at the level, or the open beyond it); a down drive sells at ≤ L − (H −
L). One trade a day. Stop: the first bar's opposite extreme (the level or the worse open); exit HOLD_BARS (3) × 30 minutes after entry, by
EXIT_TIME 15:15 at the latest.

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
    name: str = 'open_drive_30min_5bar_range_breakout'
    open_near_pct: float = float(os.environ.get('OPEN_NEAR_PCT', 10.0))
    close_in_pct: float = float(os.environ.get('CLOSE_IN_PCT', 20.0))
    atr_mult: float = float(os.environ.get('ATR_MULT', 0.5))
    atr_days: int = int(os.environ.get('ATR_DAYS', 20))
    lookback_bars: int = int(os.environ.get('LOOKBACK_BARS', 5))
    breakout_mult: float = float(os.environ.get('BREAKOUT_MULT', 1.0))
    hold_bars: int = int(os.environ.get('HOLD_BARS', 3))
    entry_cutoff: str = os.environ.get('ENTRY_CUTOFF', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=40)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, 30)
    rng = (b.High - b.Low)
    day_rng = rng.groupby(b.index.date).mean()
    groups = b.groupby(b.index.date).indices
    days = sorted(groups)
    trades = []
    for k, d in enumerate(days):
        if d < start or k < cfg.atr_days:
            continue
        idx = groups[d]
        f = b.iloc[idx[0]]
        R = f.High - f.Low
        avg = day_rng[days[k - cfg.atr_days:k]].mean()
        if R <= 0 or R < cfg.atr_mult * avg:
            continue
        up = (f.Open - f.Low) <= cfg.open_near_pct / 100 * R and (f.High - f.Close) <= cfg.close_in_pct / 100 * R
        dn = (f.High - f.Open) <= cfg.open_near_pct / 100 * R and (f.Close - f.Low) <= cfg.close_in_pct / 100 * R
        if not (up or dn):
            continue
        side = 1 if up else -1
        g = m1[m1.index.date == d]
        t_cut, t_eod = pd.Timestamp(f'{d} {cfg.entry_cutoff}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        pos = None
        for t, o, h, l in zip(g.index, g.Open.values, g.High.values, g.Low.values):
            if t < f.close_ts or t > t_cut:
                continue
            cur = b.index.searchsorted(t, side='right') - 1          # the bar t falls in
            prev = b.iloc[max(0, cur - cfg.lookback_bars):cur]
            if len(prev) < cfg.lookback_bars:
                continue
            H, L = prev.High.max(), prev.Low.min()
            lvl = H + cfg.breakout_mult * (H - L) if side > 0 else L - cfg.breakout_mult * (H - L)
            if (h >= lvl) if side > 0 else (l <= lvl):
                pos = (t, max(lvl, o) if side > 0 else min(lvl, o)); break
        if pos is None:
            continue
        et, ep = pos
        stop = f.Low if side > 0 else f.High
        t_end = min(et + pd.Timedelta(minutes=30 * cfg.hold_bars), t_eod)
        xt, xp, why = fc.exit_scan(g, et, side, stop, None, t_end, 'first-bar stop', None, f'{cfg.hold_bars} bars held')
        trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
