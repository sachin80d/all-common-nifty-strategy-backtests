"""Open = low / open = high — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json):
    Check : at CHECK_TIME (09:30), the session's open, high and low so far (NIFTY_F1 1-min bars):
            open = low (within TOL_PTS 0.1) and open ≠ high → buy; open = high → sell.
    Entry : the first trade at / after 09:30 (the 09:30 bar's open).
    Stop  : the day's open (fill at it, or the worse open of the minute that crosses it).
    Target: entry ± RR (2) × |entry − open|. A minute touching both is a stop.
    Exit  : EXIT_TIME (15:15). One trade a day.

Our 1-min bars carry every traded print, so their running high / low is the exchange's own.

    python backtest.py 2021-10-01 2026-09-30
"""
import os
import sys
from dataclasses import dataclass

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'open_equals_low_high_intraday'
    check_time: str = os.environ.get('CHECK_TIME', '09:30')
    tol_pts: float = float(os.environ.get('TOL_PTS', 0.1))
    rr: float = float(os.environ.get('RR', 2.0))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start) & (m1.index.date <= end)]
    trades = []
    for d, g in m1.groupby(m1.index.date):
        tc, t_end = pd.Timestamp(f'{d} {cfg.check_time}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        pre = g[g.index < tc]
        if pre.empty:
            continue
        o, h, l = float(pre.Open.iloc[0]), pre.High.max(), pre.Low.min()
        if abs(o - l) <= cfg.tol_pts and abs(o - h) > cfg.tol_pts:
            side = 1
        elif abs(o - h) <= cfg.tol_pts:
            side = -1
        else:
            continue
        ep, ts = fc.price_at(g, tc)
        if ep is None or (ep - o) * side <= 0:
            continue
        stop, tgt = o, ep + side * cfg.rr * abs(ep - o)
        w = g[(g.index >= ts) & (g.index < t_end)]
        out = None
        for t, bo, bh, bl in zip(w.index, w.Open, w.High, w.Low):
            if (bl <= stop) if side > 0 else (bh >= stop):
                out = (t, min(stop, bo) if side > 0 else max(stop, bo), 'stop (open)'); break
            if (bh >= tgt) if side > 0 else (bl <= tgt):
                out = (t, max(tgt, bo) if side > 0 else min(tgt, bo), f'target 1:{cfg.rr:g}'); break
        if out is None:
            xp, xt = fc.price_at(g, t_end)
            out = (xt, xp, f'time {cfg.exit_time}') if xp is not None else (g.index[-1], float(g.Close.iloc[-1]), f'time {cfg.exit_time}')
        trades.append(fc.trade_row(CHARGES, ts, out[0], side, ep, out[1], out[2], fc.lot(d, cfg.lot_mode)))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
