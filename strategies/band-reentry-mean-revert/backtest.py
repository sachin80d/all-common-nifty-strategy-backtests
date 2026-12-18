"""Bollinger band re-entry reversion — NIFTY near-month futures, intraday (MODE intraday).

Rules (defaults in strategy.json):
    Bands : SMA(BB_PERIOD 20) ± BB_STD (2) σ of BAR_MINUTES (15) bars of NIFTY_F1 from 09:15, continuous.
    Entry : long — previous close at / below the lower band and this close back above it; short — the mirror at
            the upper band. Signal bars ENTRY_FROM..LAST_ENTRY (09:30-14:45), filled at the next trade; one at a time.
    Exits : target = the middle band at the signal bar; stop SL_PCT_INTRADAY (0.5) % from the fill; SQUARE_OFF 15:15.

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
    name: str = 'bollinger_band_reentry_reversion'
    bb_period: int = int(os.environ.get('BB_PERIOD', 20))
    bb_std: float = float(os.environ.get('BB_STD', 2.0))
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 15))
    sl_pct_intraday: float = float(os.environ.get('SL_PCT_INTRADAY', 0.5))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:30')
    last_entry: str = os.environ.get('LAST_ENTRY', '14:45')
    square_off: str = os.environ.get('SQUARE_OFF', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=10)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    mid, up, lo = ta.bbands(b.Close, cfg.bb_period, cfg.bb_std)
    t0, t1 = datetime.time.fromisoformat(cfg.entry_from), datetime.time.fromisoformat(cfg.last_entry)
    trades, busy = [], None
    for i in range(1, len(b)):
        ct = b.close_ts.iloc[i]
        if ct.date() < start or not t0 <= ct.time() <= t1 or (busy is not None and ct < busy):
            continue
        c, pc = b.Close.iloc[i], b.Close.iloc[i - 1]
        side = 1 if (pc <= lo.iloc[i - 1] and c > lo.iloc[i]) else -1 if (pc >= up.iloc[i - 1] and c < up.iloc[i]) else 0
        if not side:
            continue
        d = ct.date()
        g = m1[m1.index.date == d]
        ep, et = fc.price_at(g, ct)
        if ep is None or (mid.iloc[i] - ep) * side <= 0:
            continue
        xt, xp, why = fc.exit_scan(g, et, side, ep * (1 - side * cfg.sl_pct_intraday / 100), mid.iloc[i], pd.Timestamp(f'{d} {cfg.square_off}'),
                                   f'stop {cfg.sl_pct_intraday:g}%', 'middle band', f'time {cfg.square_off}')
        trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode)))
        busy = xt
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
