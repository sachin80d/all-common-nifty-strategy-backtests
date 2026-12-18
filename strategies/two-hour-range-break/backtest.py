"""2-hour opening range breakout, opposite-side stop — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json; SYMBOL NIFTY, the source used BANKNIFTY):
    Range : NIFTY_F1 high / low 09:15..RANGE_END (11:15).
    Entry : after it, a BAR_MINUTES (5) bar closing above the high → buy at the next trade; below the low →
            sell. Signal bars up to LAST_ENTRY (14:45); at most one long and one short a day, one at a time.
    Stop  : the range's other side. Target: TARGET_WIDTH_MULT (1) × the range width from the fill ('width';
            'points' = TARGET_POINTS). SQUARE_OFF 15:15 (fut_common.exit_scan).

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
    name: str = 'orb_2hr_banknifty_opposite_stop'
    range_end: str = os.environ.get('RANGE_END', '11:15')
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    target_mode: str = os.environ.get('TARGET_MODE', 'width')
    target_width_mult: float = float(os.environ.get('TARGET_WIDTH_MULT', 1.0))
    target_points: float = float(os.environ.get('TARGET_POINTS', 150))
    last_entry: str = os.environ.get('LAST_ENTRY', '14:45')
    square_off: str = os.environ.get('SQUARE_OFF', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start) & (m1.index.date <= end)]
    trades = []
    for d, g in m1.groupby(m1.index.date):
        tr = pd.Timestamp(f'{d} {cfg.range_end}')
        r = g[g.index < tr]
        if r.empty:
            continue
        hi, lo = r.High.max(), r.Low.min()
        tgt_d = cfg.target_width_mult * (hi - lo) if cfg.target_mode == 'width' else cfg.target_points
        b = fc.session_bars(g, cfg.bar_minutes)
        b = b[(b.close_ts > tr) & (b.close_ts <= pd.Timestamp(f'{d} {cfg.last_entry}'))]
        t_end = pd.Timestamp(f'{d} {cfg.square_off}')
        used, busy = set(), None
        for _, x in b.iterrows():
            if busy is not None and x.close_ts < busy:
                continue
            side = 1 if x.Close > hi else -1 if x.Close < lo else 0
            if not side or side in used:
                continue
            ep, et = fc.price_at(g, x.close_ts)
            if ep is None:
                continue
            stop = lo if side > 0 else hi
            xt, xp, why = fc.exit_scan(g, et, side, stop, ep + side * tgt_d, t_end, 'range stop', 'target', f'time {cfg.square_off}')
            trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode)))
            used.add(side)
            busy = xt
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
