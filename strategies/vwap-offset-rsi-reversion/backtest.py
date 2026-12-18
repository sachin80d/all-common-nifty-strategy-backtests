"""VWAP band + RSI extreme mean reversion back to VWAP — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json): BAR_MINUTES (5) session-anchored bars; Wilder RSI(RSI_PERIOD 14) on the
back-adjusted close series, continuous (WARMUP_DAYS 5); the session VWAP of NIFTY_F1. A bar closing ENTRY_FROM..ENTRY_TO (09:30..15:00)
at or below VWAP × (1 − BAND_PCT 0.3 %) with RSI ≤ RSI_OS (30) buys at the next trade; at or above VWAP × (1 + 0.3 %) with RSI ≥ RSI_OB
(70) sells. Exits on 1-min bars: stop STOP_PCT (0.3) % of entry against (the level, or the worse open; a minute touching both is a stop);
target — a touch of the session VWAP as it stands (the previous minute's); EXIT_TIME 15:14. One trade at a time; re-entry on the next
qualifying bar after the exit.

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
    name: str = 'vwap_band_rsi_mean_reversion_scalp'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    band_pct: float = float(os.environ.get('BAND_PCT', 0.3))
    rsi_period: int = int(os.environ.get('RSI_PERIOD', 14))
    rsi_os: float = float(os.environ.get('RSI_OS', 30.0))
    rsi_ob: float = float(os.environ.get('RSI_OB', 70.0))
    stop_pct: float = float(os.environ.get('STOP_PCT', 0.3))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:30')
    entry_to: str = os.environ.get('ENTRY_TO', '15:00')
    exit_time: str = os.environ.get('EXIT_TIME', '15:14')
    warmup_days: int = int(os.environ.get('WARMUP_DAYS', 5))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    adj, _ = fc.load_adjusted()
    adj = adj[(adj.index.date >= start - datetime.timedelta(days=cfg.warmup_days * 2 + 4)) & (adj.index.date <= end)]
    raw = fc.load('NIFTY_F1')
    raw = raw[(raw.index.date >= start) & (raw.index.date <= end)]
    b = fc.session_bars(adj, cfg.bar_minutes)
    rsi = ta.rsi(b.Close, cfg.rsi_period)
    rb = fc.session_bars(raw, cfg.bar_minutes)
    vw = ta.vwap(raw)
    trades = []
    for d, idx in rb.groupby(rb.index.date).indices.items():
        g = raw[raw.index.date == d]
        vwd = vw[vw.index.date == d]
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        free = None
        for i in idx:
            ct = rb.close_ts.iloc[i]
            if ct < pd.Timestamp(f'{d} {cfg.entry_from}') or ct > pd.Timestamp(f'{d} {cfg.entry_to}') or (free and ct < free):
                continue
            r = rsi.get(rb.index[i], np.nan)
            v = vwd.get(ct - pd.Timedelta(minutes=1), np.nan)
            c = rb.Close.iloc[i]
            side = 1 if (c <= v * (1 - cfg.band_pct / 100) and r <= cfg.rsi_os) else -1 if (c >= v * (1 + cfg.band_pct / 100) and r >= cfg.rsi_ob) else 0
            if not side:
                continue
            ep, et = fc.price_at(g, ct)
            if ep is None:
                continue
            stop = ep * (1 - side * cfg.stop_pct / 100)
            out = None
            w = g[(g.index >= et) & (g.index < t_end)]
            for t, o, h, l in zip(w.index, w.Open.values, w.High.values, w.Low.values):
                if (l <= stop) if side > 0 else (h >= stop):
                    out = (t, stop if t == et else (min(stop, o) if side > 0 else max(stop, o)), f'{cfg.stop_pct:g}% stop'); break
                vv = vwd.get(t - pd.Timedelta(minutes=1), np.nan)
                if t != et and np.isfinite(vv) and ((h >= vv) if side > 0 else (l <= vv)):
                    out = (t, max(vv, o) if side > 0 else min(vv, o), 'VWAP touch'); break
            if out is None:
                out = fc.exit_scan(g, t_end, side, None, None, t_end, time_why=f'time {cfg.exit_time}')
            trades.append(fc.trade_row(CHARGES, et, out[0], side, ep, out[1], out[2], fc.lot(d, cfg.lot_mode)))
            free = out[0] + pd.Timedelta(seconds=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
