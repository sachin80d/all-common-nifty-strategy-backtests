"""Supertrend intraday (session window) — NIFTY near-month futures.

Rules (defaults in strategy.json):
    Bars  : BAR_MINUTES (5) bars of the rolled near-month future, anchored at 09:15 each
            session. Supertrend(ATR_PERIOD 10, MULTIPLIER 3) runs continuously across
            sessions: Wilder ATR on true range, bands (H+L)/2 ± mult × ATR with the usual
            final-band ratchet; the trend flips when a bar closes through the prior band.
    Entry : a bar closing ENTRY_FROM..ENTRY_TO (09:30-15:00) that flips the trend up → buy
            1 lot at the next tick after it closes. DIRECTION=both also sells on a flip down.
    Exit  : a bar closing back through the line (flip the other way) → exit at the next
            tick; anything open at EXIT_TIME (15:15) is squared off. Only a new flip opens a
            new trade (several a day possible).

Execution: "next tick" = the open of the 1-minute bar starting when the 5-minute bar closes
(fut_common: bars are left-labelled). Costs: costs.py model, futures rates, 2 orders a trade.

    python backtest.py 2021-10-01 2026-09-30
"""
import argparse
import datetime
import json
import os
import sys
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'supertrend_intraday_session_window'
    atr_period: int = int(os.environ.get('ATR_PERIOD', 10))
    multiplier: float = float(os.environ.get('MULTIPLIER', 3.0))
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    direction: str = os.environ.get('DIRECTION', 'long_only')        # 'long_only' | 'both'
    entry_from: str = os.environ.get('ENTRY_FROM', '09:30')
    entry_to: str = os.environ.get('ENTRY_TO', '15:00')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')               # 'fixed' (65) | 'site'
    run_tag: str = os.environ.get('RUN_TAG', '')


def supertrend(b, n, mult):
    """+1 / -1 trend per bar (pandas_ta convention)."""
    h, l, c = b.High.values, b.Low.values, b.Close.values
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)
    atr = pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().values
    hl2 = (h + l) / 2
    up, lo = hl2 + mult * atr, hl2 - mult * atr
    d = np.ones(len(b), dtype=int)
    for i in range(1, len(b)):
        if c[i] > up[i - 1]:
            d[i] = 1
        elif c[i] < lo[i - 1]:
            d[i] = -1
        else:
            d[i] = d[i - 1]
            if d[i] > 0 and lo[i] < lo[i - 1]:
                lo[i] = lo[i - 1]
            if d[i] < 0 and up[i] > up[i - 1]:
                up[i] = up[i - 1]
    return d


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=30)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    b['dir'] = supertrend(b, cfg.atr_period, cfg.multiplier)
    b = b[b.index.date >= start]
    t_from, t_to = (datetime.time.fromisoformat(x) for x in (cfg.entry_from, cfg.entry_to))
    t_exit = datetime.time.fromisoformat(cfg.exit_time)
    trades, pos = [], None                        # pos = (side, entry_ts, entry_px)

    def close(ts, reason):
        px, at = fc.price_at(m1, ts)
        side, ets, epx = pos
        trades.append(fc.trade_row(CHARGES, ets, at, side, epx, px, reason, fc.lot(ets.date(), cfg.lot_mode)))

    prev = None
    for ts, r in b.iterrows():
        ct = r.close_ts
        if pos and (ct.date() != pos[1].date() or ct.time() >= t_exit):
            close(pd.Timestamp.combine(pos[1].date(), t_exit), f'time {cfg.exit_time}')
            pos = None
        flip = prev is not None and r.dir != prev
        prev = r.dir
        if not flip:
            continue
        if pos and r.dir != pos[0]:
            close(ct, 'supertrend flip')
            pos = None
        if pos is None and t_from <= ct.time() <= t_to and (r.dir > 0 or cfg.direction == 'both'):
            px, at = fc.price_at(m1, ct)
            if px is not None:
                pos = (int(r.dir), at, px)
    return pd.DataFrame(trades)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('start', nargs='?', default='2021-10-01')
    ap.add_argument('end', nargs='?', default='2026-09-30')
    a = ap.parse_args()
    cfg = Config()
    print(f'{cfg.name}: {asdict(cfg)}')
    out_dir = os.path.join(HERE, 'trade_logs')
    start, end = datetime.date.fromisoformat(a.start), datetime.date.fromisoformat(a.end)
    fc.report(run_period(cfg, start, end), cfg.name, start, end, out_dir, run_tag=cfg.run_tag)


if __name__ == '__main__':
    main()
