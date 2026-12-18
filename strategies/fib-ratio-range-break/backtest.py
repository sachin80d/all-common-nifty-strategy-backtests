"""Golden-ratio breakout — NIFTY near-month futures, intraday (the source traded BANKNIFTY; SYMBOL NIFTY).

Rules (defaults in strategy.json):
    Levels: G = RATIO (0.618) × ((previous session's high − low) + (first OR_MINUTES 10 minutes' high − low)), NIFTY_F1;
            upper = previous close + G, lower = previous close − G.
    Entry : after the opening range, the first trade above upper buys 1, below lower sells 1 (at the level or the
            minute's open on a gap); first trigger of the day only, none after LAST_ENTRY (14:30).
    Exits : stop SL_PCT (0.5) %, target TARGET_PCT (2) % of entry (fut_common.exit_scan); EXIT_TIME 15:15.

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
    name: str = 'banknifty_golden_ratio_breakout'
    or_minutes: int = int(os.environ.get('OR_MINUTES', 10))
    ratio: float = float(os.environ.get('RATIO', 0.618))
    sl_pct: float = float(os.environ.get('SL_PCT', 0.5))
    target_pct: float = float(os.environ.get('TARGET_PCT', 2.0))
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
        p = dd[dd.index < d]
        if p.empty:
            continue
        p = p.iloc[-1]
        t_or = pd.Timestamp(f'{d} 09:15') + pd.Timedelta(minutes=cfg.or_minutes)
        orb = g[g.index < t_or]
        G = cfg.ratio * ((p.High - p.Low) + (orb.High.max() - orb.Low.min()))
        up, dn = p.Close + G, p.Close - G
        w = g[(g.index >= t_or) & (g.index <= pd.Timestamp(f'{d} {cfg.last_entry}'))]
        hit = w[(w.High > up) | (w.Low < dn)]
        if hit.empty:
            continue
        t, o = hit.index[0], float(hit.Open.iloc[0])
        side = 1 if hit.High.iloc[0] > up else -1
        ep = max(up, o) if side > 0 else min(dn, o)
        xt, xp, why = fc.exit_scan(g, t, side, ep * (1 - side * cfg.sl_pct / 100), ep * (1 + side * cfg.target_pct / 100),
                                   pd.Timestamp(f'{d} {cfg.exit_time}'), f'stop {cfg.sl_pct:g}%', f'target {cfg.target_pct:g}%', 'time')
        trades.append(fc.trade_row(CHARGES, t, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode)))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
