"""Volatility breakout from the open ± half yesterday's range — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json; ANCHOR open, BAND range, STOP_MODE anchor):
    Levels: anchor = today's open (NIFTY_F1); upper / lower = anchor ± K (0.5) × yesterday's high − low ('atr' = ATR_K × ATR(14)).
    Entry : the first 1-min bar closing above upper after a close at / below it → buy at the next trade; a fresh close below lower → sell.
            Signal bars up to LAST_ENTRY (14:30); one trade a day.
    Exits : stop back at the anchor ('pct' = SL_PCT 2 %); target TP_PCT (4) %; EXIT_TIME 15:15 (fut_common.exit_scan).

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
    name: str = 'prev_bar_range_volatility_breakout'
    anchor: str = os.environ.get('ANCHOR', 'open')
    band: str = os.environ.get('BAND', 'range')
    k: float = float(os.environ.get('K', 0.5))
    atr_k: float = float(os.environ.get('ATR_K', 0.3))
    stop_mode: str = os.environ.get('STOP_MODE', 'anchor')
    sl_pct: float = float(os.environ.get('SL_PCT', 2.0))
    tp_pct: float = float(os.environ.get('TP_PCT', 4.0))
    last_entry: str = os.environ.get('LAST_ENTRY', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=30)) & (m1.index.date <= end)]
    dd = ta.daily(m1)
    atr = ta.atr(dd, 14)
    dd.index = atr.index = dd.index.date
    trades = []
    for d, g in m1[m1.index.date >= start].groupby(m1[m1.index.date >= start].index.date):
        prev = [x for x in dd.index if x < d]
        if not prev:
            continue
        p = prev[-1]
        a = float(g.Open.iloc[0]) if cfg.anchor == 'open' else dd.Close[p]
        w = cfg.k * (dd.High[p] - dd.Low[p]) if cfg.band == 'range' else cfg.atr_k * atr[p]
        up, lo = a + w, a - w
        c = g.Close
        w_ = g[g.index <= pd.Timestamp(f'{d} {cfg.last_entry}') - pd.Timedelta(minutes=1)]
        cu = w_[(w_.Close > up) & (c.shift().reindex(w_.index) <= up)]
        cd = w_[(w_.Close < lo) & (c.shift().reindex(w_.index) >= lo)]
        cand = [(cu.index[0], 1)] if len(cu) else []
        if len(cd) and (not cand or cd.index[0] < cand[0][0]):
            cand = [(cd.index[0], -1)]
        if not cand:
            continue
        t, side = cand[0]
        ep, et = fc.price_at(g, t + pd.Timedelta(minutes=1))
        if ep is None:
            continue
        stop = a if cfg.stop_mode == 'anchor' else ep * (1 - side * cfg.sl_pct / 100)
        xt, xp, why = fc.exit_scan(g, et, side, stop, ep * (1 + side * cfg.tp_pct / 100), pd.Timestamp(f'{d} {cfg.exit_time}'),
                                   'stop at open' if cfg.stop_mode == 'anchor' else f'stop {cfg.sl_pct:g}%', f'target {cfg.tp_pct:g}%', f'time {cfg.exit_time}')
        trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
