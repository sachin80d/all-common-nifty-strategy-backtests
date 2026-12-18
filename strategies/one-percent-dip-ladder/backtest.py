"""Buy 1% dips (gap down at the open / 1% below the open at the close), 1% target per lot, no stop — NIFTY near-month futures.

Rules (defaults in strategy.json): buy 1 lot of NIFTY_F1 at OPEN_CHECK (09:20) when the session opened ≥ GAP_PCT
(1) % below the previous close, and/or at CLOSE_CHECK (15:20) when the future is ≥ 1 % below the session's open; each qualifying check
adds a lot while fewer than MAX_OPEN_LOTS (5) are open; none on a futures expiry day. Each lot sells on its own when the future trades
TARGET_PCT (1) % above that lot's entry (the level, or the better open). No stop. Lots open on the expiry day close at ROLL_TIME (15:15)
and (ROLL_OPEN_LOTS) are bought again at 09:20 next session, the target shifted by the roll gap. Each segment is one trade row.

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
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'gap_down_dip_buy_1pct_target'
    gap_pct: float = float(os.environ.get('GAP_PCT', 1.0))
    target_pct: float = float(os.environ.get('TARGET_PCT', 1.0))
    open_check: str = os.environ.get('OPEN_CHECK', '09:20')
    close_check: str = os.environ.get('CLOSE_CHECK', '15:20')
    max_open_lots: int = int(os.environ.get('MAX_OPEN_LOTS', 5))
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    roll_open_lots: bool = os.environ.get('ROLL_OPEN_LOTS', '1') != '0'
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=7)) & (m1.index.date <= end)]
    rolls = set(fc.f1_roll_days())
    days = sorted(set(m1.index.date))
    by_day = {k: g for k, g in m1.groupby(m1.index.date)}
    trades, lots, carry = [], [], []                  # lots: [entry_ts, entry_px, target]

    def close(lot_, ts, px, why):
        trades.append(fc.trade_row(CHARGES, lot_[0], ts, 1, lot_[1], px, why, fc.lot(lot_[0].date(), cfg.lot_mode), target=round(lot_[2], 2)))

    def scan(g, t0, t1):
        for L in list(lots):
            w = g[(g.index >= max(t0, L[0])) & (g.index < t1)]
            w = w[w.index > L[0]]
            hit = w[w.High >= L[2]]
            if len(hit):
                close(L, hit.index[0], max(L[2], float(hit.Open.iloc[0])), 'target')
                lots.remove(L)

    for k, d in enumerate(days):
        if d < start or k == 0:
            continue
        g = by_day[d]
        if carry:
            px, t = fc.price_at(g, pd.Timestamp(f'{d} {cfg.open_check}'))
            for old_px, tgt in carry:
                lots.append([t, px, tgt + (px - old_px)])
            carry = []
        prev_close, o = float(by_day[days[k - 1]].Close.iloc[-1]), float(g.Open.iloc[0])
        t_open, t_close = pd.Timestamp(f'{d} {cfg.open_check}'), pd.Timestamp(f'{d} {cfg.close_check}')
        scan(g, g.index[0], t_open)
        if d not in rolls and o <= prev_close * (1 - cfg.gap_pct / 100) and len(lots) < cfg.max_open_lots:
            px, t = fc.price_at(g, t_open)
            if px is not None:
                lots.append([t, px, px * (1 + cfg.target_pct / 100)])
        if d in rolls:
            t_roll = pd.Timestamp(f'{d} {cfg.roll_time}')
            scan(g, t_open, t_roll)
            px, t = fc.price_at(g, t_roll)
            if px is None:
                px, t = float(g.Close.iloc[-1]), g.index[-1]
            for L in lots:
                close(L, t, px, 'expiry')
                if cfg.roll_open_lots:
                    carry.append((px, L[2]))
            lots = []
            continue
        scan(g, t_open, t_close)
        px, t = fc.price_at(g, t_close)
        if px is not None and px <= o * (1 - cfg.gap_pct / 100) and len(lots) < cfg.max_open_lots:
            lots.append([t, px, px * (1 + cfg.target_pct / 100)])
        scan(g, t_close, g.index[-1] + pd.Timedelta(minutes=1))
    for L in lots:
        close(L, m1.index[-1], float(m1.Close.iloc[-1]), 'end of data')
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
