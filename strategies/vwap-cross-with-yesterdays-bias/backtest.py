"""VWAP cross with yesterday's VWAP bias — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json):
    VWAP  : session VWAP of NIFTY_F1 (volume-weighted typical price); yesterday's VWAP = its last value.
    Signal: a BAR_MINUTES (15) bar closes above yesterday's VWAP and crosses above today's (previous bar
            closed at / below it) → long; the mirror below both → short.
    Entry : the first trade beyond the signal bar's high (low) within ENTRY_WINDOW_BARS (2) bars, by
            LAST_ENTRY (14:45); at the level or a gap's open. First entry of the day only.
    Exit  : stop SL_PCT (0.1) %, target TGT_PCT (0.15) % of entry (fut_common.exit_scan), SQUARE_OFF 15:15.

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
    name: str = 'vwap_prevday_vwap_bias_intraday'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 15))
    entry_window_bars: int = int(os.environ.get('ENTRY_WINDOW_BARS', 2))
    sl_pct: float = float(os.environ.get('SL_PCT', 0.1))
    tgt_pct: float = float(os.environ.get('TGT_PCT', 0.15))
    last_entry: str = os.environ.get('LAST_ENTRY', '14:45')
    square_off: str = os.environ.get('SQUARE_OFF', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=7)) & (m1.index.date <= end)]
    vw = ta.vwap(m1)
    yv = vw.groupby(vw.index.date).last().shift()
    trades = []
    for d, g in m1[m1.index.date >= start].groupby(m1[m1.index.date >= start].index.date):
        pv = yv.get(d)
        if pv is None or not pv == pv:
            continue
        b = fc.session_bars(g, cfg.bar_minutes)
        v = vw.reindex(b.close_ts - pd.Timedelta(minutes=1)).values
        t_last, t_end = pd.Timestamp(f'{d} {cfg.last_entry}'), pd.Timestamp(f'{d} {cfg.square_off}')
        entry = None
        for i in range(1, len(b)):
            c, pc = b.Close.iloc[i], b.Close.iloc[i - 1]
            side = 1 if (c > pv and c > v[i] and pc <= v[i - 1]) else -1 if (c < pv and c < v[i] and pc >= v[i - 1]) else 0
            if not side:
                continue
            lvl = b.High.iloc[i] if side > 0 else b.Low.iloc[i]
            lo_t = b.close_ts.iloc[i]
            hi_t = b.close_ts.iloc[min(i + cfg.entry_window_bars, len(b) - 1)]
            w = g[(g.index >= lo_t) & (g.index < hi_t) & (g.index <= t_last)]
            hit = w[(w.High > lvl) if side > 0 else (w.Low < lvl)]
            if len(hit):
                o = float(hit.Open.iloc[0])
                entry = (side, hit.index[0], max(lvl, o) if side > 0 else min(lvl, o)); break
        if entry is None:
            continue
        side, et, ep = entry
        xt, xp, why = fc.exit_scan(g, et, side, ep * (1 - side * cfg.sl_pct / 100), ep * (1 + side * cfg.tgt_pct / 100), t_end, time_why=f'time {cfg.square_off}')
        trades.append(fc.trade_row(CHARGES, et, xt, side, ep, xp, why, fc.lot(d, cfg.lot_mode)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
