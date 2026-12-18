"""PCR Bollinger-band breakout — NIFTY near-month futures, positional.

Rules (defaults in strategy.json):
    PCR   : once a day at SIGNAL_TIME (15:20), put OI / call OI over every stored strike of the nearest expiry not expiring that
            day (options archive OI as of the last bar before 15:20).
    Bands : mean ± BAND_SIGMA (1.5) σ of the last WINDOW (20) daily readings, today's included.
    Entry : flat — PCR crosses up through the upper band (yesterday at / below its band) → buy at ENTRY_TIME (09:20) next session;
            down through the lower band → sell (DIRECTION both).
    Stop  : STOP_PCT (1) % of the entry price, on the whole trade across rolls (back-adjusted future).
    Exit  : at 15:20 of a session (entry session included) when PCR has crossed back over the mean.
    Roll  : held through on the back-adjusted rolled future (2 extra orders per roll).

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
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'pcr_bollinger_breakout_futures'
    window: int = int(os.environ.get('WINDOW', 20))
    band_sigma: float = float(os.environ.get('BAND_SIGMA', 1.5))
    stop_pct: float = float(os.environ.get('STOP_PCT', 1.0))
    direction: str = os.environ.get('DIRECTION', 'both')
    signal_time: str = os.environ.get('SIGNAL_TIME', '15:20')
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def pcr(d, t):
    day = io.Day(d, min_dte=1)
    if not day.ok or 'OI' not in day.ch:
        return np.nan
    o = day.ch[day.ch.index < t]
    o = o[o.index == o.index.max()]
    c, p = o[o.symbol.str.endswith('CE')].OI.sum(), o[o.symbol.str.endswith('PE')].OI.sum()
    return p / c if c else np.nan


def run_period(cfg, start, end):
    days = io.sessions(start - datetime.timedelta(days=45), end)
    ser = pd.Series({d: pcr(d, pd.Timestamp(f'{d} {cfg.signal_time}')) for d in days}).dropna()
    m = ser.rolling(cfg.window).mean()
    sd = ser.rolling(cfg.window).std(ddof=0)
    up, lo = m + cfg.band_sigma * sd, m - cfg.band_sigma * sd
    adj, rolls = fc.load_adjusted()
    adj = adj[(adj.index.date >= start) & (adj.index.date <= end)]
    trades, pos, i = [], None, 0
    idx = list(ser.index)
    while i < len(idx):
        d = idx[i]
        if d < start or i == 0 or not np.isfinite(up.iloc[i - 1]):
            i += 1; continue
        side = 1 if (ser.iloc[i] > up.iloc[i] and ser.iloc[i - 1] <= up.iloc[i - 1]) else \
            -1 if (ser.iloc[i] < lo.iloc[i] and ser.iloc[i - 1] >= lo.iloc[i - 1]) else 0
        if side and ((side > 0 and cfg.direction == 'short_only') or (side < 0 and cfg.direction == 'long_only')):
            side = 0
        if not side or i + 1 >= len(idx):
            i += 1; continue
        e_day = idx[i + 1]
        ep, et = fc.price_at(adj, pd.Timestamp(f'{e_day} {cfg.entry_time}'))
        if ep is None:
            i += 1; continue
        stop = ep * (1 - side * cfg.stop_pct / 100)
        out, j = None, i + 1
        while j < len(idx):
            x = idx[j]
            g = adj[(adj.index.date == x) & (adj.index >= et) & (adj.index < pd.Timestamp(f'{x} {cfg.signal_time}'))]
            hit = g[(g.Low <= stop) if side > 0 else (g.High >= stop)]
            if len(hit):
                o = float(hit.Open.iloc[0])
                out = (hit.index[0], min(stop, o) if side > 0 else max(stop, o), f'stop {cfg.stop_pct:g}%'); break
            if (side > 0 and ser.iloc[j] < m.iloc[j]) or (side < 0 and ser.iloc[j] > m.iloc[j]):
                xp, xt = fc.price_at(adj, pd.Timestamp(f'{x} {cfg.signal_time}'))
                if xp is not None:
                    out = (xt, xp, 'PCR back over the mean'); break
            j += 1
        if out is None:
            break
        trades.append(fc.trade_row(CHARGES, et, out[0], side, ep, out[1], out[2], fc.lot(e_day, cfg.lot_mode), rolls=fc.n_rolls(rolls, et, out[0])))
        i = idx.index(out[0].date()) if out[0].date() in idx else j
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
