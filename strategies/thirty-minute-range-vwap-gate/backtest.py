"""30-minute ORB with a range-width and VWAP filter — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json):
    Range : NIFTY_F1 high / low 09:15..OR_END (09:45); skip the day if narrower than MIN_OR_WIDTH_PTS (40).
    Entry : BAR_MINUTES (5) bars from 09:45: a bar closing above the high and above the session VWAP buys 1, below the
            low and below VWAP sells, at the next trade; signal bars close by ENTRY_CUTOFF (13:30); one trade a day.
    Exits : stop STOP_AT opposite (the range's other side; 'mid' = its middle); target TARGET_R (2) × the entry-to-stop
            distance (fut_common.exit_scan); SQUARE_OFF 14:30. CAPITAL 0 → 1 lot.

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
    name: str = 'orb_30min_range_width_vwap_filter'
    or_end: str = os.environ.get('OR_END', '09:45')
    min_or_width_pts: float = float(os.environ.get('MIN_OR_WIDTH_PTS', 40))
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    entry_cutoff: str = os.environ.get('ENTRY_CUTOFF', '13:30')
    square_off: str = os.environ.get('SQUARE_OFF', '14:30')
    stop_at: str = os.environ.get('STOP_AT', 'opposite')
    target_r: float = float(os.environ.get('TARGET_R', 2.0))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start) & (m1.index.date <= end)]
    vw = ta.vwap(m1)
    trades = []
    for d, g in m1.groupby(m1.index.date):
        t_or = pd.Timestamp(f'{d} {cfg.or_end}')
        r = g[g.index < t_or]
        if r.empty:
            continue
        hi, lo = r.High.max(), r.Low.min()
        if hi - lo < cfg.min_or_width_pts:
            continue
        b = fc.session_bars(g, cfg.bar_minutes)
        b = b[(b.close_ts > t_or) & (b.close_ts <= pd.Timestamp(f'{d} {cfg.entry_cutoff}'))]
        sig = None
        for _, x in b.iterrows():
            v = float(vw[vw.index < x.close_ts].iloc[-1])
            if x.Close > hi and x.Close > v:
                sig = (1, x.close_ts); break
            if x.Close < lo and x.Close < v:
                sig = (-1, x.close_ts); break
        if sig is None:
            continue
        side, ct = sig
        ep, et = fc.price_at(g, ct)
        if ep is None:
            continue
        stop = (lo if side > 0 else hi) if cfg.stop_at == 'opposite' else (hi + lo) / 2
        if (ep - stop) * side <= 0:
            continue
        xt, xp, why = fc.exit_scan(g, et, side, stop, ep + side * cfg.target_r * abs(ep - stop), pd.Timestamp(f'{d} {cfg.square_off}'),
                                   'stop (range opposite)', f'target {cfg.target_r:g}R', f'square-off {cfg.square_off}')
        trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode)))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
