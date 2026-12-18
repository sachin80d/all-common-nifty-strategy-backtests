"""Daily MACD cross + Supertrend flip books, gated by ADX > 25 — NIFTY near-month futures, positional.

Rules (defaults in strategy.json):
    Bars  : NIFTY_F1 daily; ADX(ADX_PERIOD 14), MACD(12, 26, 9) line vs signal, Supertrend(ST_PERIOD 10, ST_MULT 3).
    Entry : a MACD cross (or a Supertrend flip) on a close with ADX > ADX_MIN (25) opens / reverses that signal's own book (1 lot each,
            two books) at the next session's first trade.
    Exit  : a close with ADX < 25 closes both books at the next session's first trade ("ADX below"). Rolls: fut_common.run_schedule
            (net position = the two books' sum; a book's flip changes it by 2 lots).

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
    name: str = 'macd_supertrend_adx_gated_daily'
    adx_period: int = int(os.environ.get('ADX_PERIOD', 14))
    adx_min: float = float(os.environ.get('ADX_MIN', 25.0))
    st_period: int = int(os.environ.get('ST_PERIOD', 10))
    st_mult: float = float(os.environ.get('ST_MULT', 3.0))
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=200)) & (m1.index.date <= end)]
    d = ta.daily(m1)
    adx, _, _ = ta.adx(d, cfg.adx_period)
    line, sig, _ = ta.macd(d.Close)
    st, _ = ta.supertrend(d, cfg.st_period, cfg.st_mult)
    first = m1.groupby(m1.index.date).apply(lambda g: g.index[0])
    days = list(first.index)
    books = {'macd': 0, 'st': 0}
    sched = []
    for i in range(1, len(d)):
        t = d.index[i].date()
        if t < start or days.index(t) + 1 >= len(days):
            continue
        nx = first[days[days.index(t) + 1]]
        before = sum(books.values())
        if adx.iloc[i] > cfg.adx_min:
            if line.iloc[i] > sig.iloc[i] and line.iloc[i - 1] <= sig.iloc[i - 1]:
                books['macd'] = 1
            elif line.iloc[i] < sig.iloc[i] and line.iloc[i - 1] >= sig.iloc[i - 1]:
                books['macd'] = -1
            if st.iloc[i] != st.iloc[i - 1]:
                books['st'] = int(st.iloc[i])
        elif adx.iloc[i] < cfg.adx_min:
            books = {'macd': 0, 'st': 0}
        after = sum(books.values())
        if after != before:
            sched.append((nx, after, 'ADX below 25' if after == 0 and adx.iloc[i] < cfg.adx_min else 'signal'))
    return fc.run_schedule(m1[m1.index.date >= start], sched, CHARGES, cfg.lot_mode, cfg.roll_time)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
