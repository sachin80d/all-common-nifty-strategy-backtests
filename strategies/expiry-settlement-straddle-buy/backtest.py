"""Expiry-day long ATM straddle in the last minutes — NIFTY weekly expiry day.

Rules (defaults in strategy.json):
    Entry : on the weekly's expiry day, ENTRY_BEFORE_CLOSE (10) minutes before the session's close: buy the ATM call
            and put of the expiring weekly, 1 each.
    Target: the straddle worth TARGET_MULT (2) × what was paid (both sold together, at that level). No stop.
    Exit  : EXIT_BEFORE_CLOSE (2) minutes before the close.
The session close is 15:30 here throughout (the 15:30-15:40 minutes from Aug 2026 are not in our data).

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
    name: str = 'expiry_day_long_atm_straddle_1520_settlement_window'
    entry_before_close: int = int(os.environ.get('ENTRY_BEFORE_CLOSE', 10))
    exit_before_close: int = int(os.environ.get('EXIT_BEFORE_CLOSE', 2))
    target_mult: float = float(os.environ.get('TARGET_MULT', 2.0))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok or day.dte != 0:
            continue
        close = pd.Timestamp(f'{d} 15:30')
        t0, t1 = close - pd.Timedelta(minutes=cfg.entry_before_close), close - pd.Timedelta(minutes=cfg.exit_before_close)
        k = day.atm(t0)
        if k is None:
            continue
        s = {c: day.sym(k, c) for c in ('CE', 'PE')}
        e = {c: day.at(s[c], t0) for c in s}
        if None in e.values():
            continue
        D = sum(e.values())
        idx = pd.date_range(t0, t1 - pd.Timedelta(minutes=1), freq='1min')
        cols = {c: day.bars(s[c]).reindex(idx).ffill().fillna(e[c]) for c in s}
        out = None
        for i, ts in enumerate(idx):
            if i and cols['CE'].Close.iloc[i] + cols['PE'].Close.iloc[i] >= cfg.target_mult * D:
                out = (ts, cfg.target_mult * D, 'target'); break
        if out is None:
            out = (t1, sum(io.price_at_or_before(day.bars(s[c]), t1) or e[c] for c in s), 'pre-close exit')
        xt, X, why = out
        qty = fc.lot(d, cfg.lot_mode)
        gross = (X - D) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=X * qty, buy=D * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=t0, exit_time=xt, side='long', exit_reason=why, strike=k, qty=qty, orders=4,
                           entry_px=round(D, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                           taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(D * qty)))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
