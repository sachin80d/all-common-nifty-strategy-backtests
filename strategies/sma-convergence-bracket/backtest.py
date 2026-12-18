"""1-min SMA 5 / 50 cross or convergence scalp with a trailing bracket — NIFTY near-month futures, intraday (VARIANT both).

Rules (defaults in strategy.json): 1-min bars of NIFTY_F1 per session (the averages restart each morning). D =
SMA(FAST 5) − SMA(SLOW 50). On a bar closing ENTRY_FROM..ENTRY_TO (10:21..14:15), at the next print: A (cross) — D < 0 for the 4 bars before
the last 2 and D > 0 for the last 2 → buy (mirror sells); B (convergence) — D < 0 for the last 6 bars, rising on each, and the latest D >
−BAND_PCT (0.02) % of the price → buy (mirror sells). Stop SL_PCT (0.75) % from entry, trailing: each TRAIL_TICKS (20) × TICK_SIZE (0.05) =
1 point of best gain moves it 1 point (best gain from minute highs / lows; the same minute re-checked after a move); target TARGET_PCT (1) %.
Levels fill at the level or the worse / better open. SQUARE_OFF 14:58. One trade at a time; none once the day's realised loss exceeds
DAILY_LOSS_CAP_PCT (1.5) % of price × quantity.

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
import pos_options as po                      # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'sma5_sma50_convergence_scalp_bracket'
    fast: int = int(os.environ.get('FAST', 5))
    slow: int = int(os.environ.get('SLOW', 50))
    variant: str = os.environ.get('VARIANT', 'both')
    band_pct: float = float(os.environ.get('BAND_PCT', 0.02))
    entry_from: str = os.environ.get('ENTRY_FROM', '10:21')
    entry_to: str = os.environ.get('ENTRY_TO', '14:15')
    sl_pct: float = float(os.environ.get('SL_PCT', 0.75))
    target_pct: float = float(os.environ.get('TARGET_PCT', 1.0))
    trail_ticks: int = int(os.environ.get('TRAIL_TICKS', 20))
    tick_size: float = float(os.environ.get('TICK_SIZE', 0.05))
    daily_loss_cap_pct: float = float(os.environ.get('DAILY_LOSS_CAP_PCT', 1.5))
    square_off: str = os.environ.get('SQUARE_OFF', '14:58')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start) & (m1.index.date <= end)]
    step = cfg.trail_ticks * cfg.tick_size
    trades = []
    for d, g in m1.groupby(m1.index.date):
        c = g.Close
        D = (c.rolling(cfg.fast).mean() - c.rolling(cfg.slow).mean()).values
        cv, idx = c.values, g.index
        t_sq = pd.Timestamp(f'{d} {cfg.square_off}')
        lo, hi = pd.Timestamp(f'{d} {cfg.entry_from}'), pd.Timestamp(f'{d} {cfg.entry_to}')
        free, lost = None, 0.0
        qty = fc.lot(d, cfg.lot_mode)
        for i in range(6, len(g)):
            ct = idx[i] + pd.Timedelta(minutes=1)
            if not (lo <= ct <= hi) or (free and ct < free):
                continue
            if lost > cfg.daily_loss_cap_pct / 100 * cv[i] * qty:
                break
            w = D[i - 5:i + 1]
            if not np.isfinite(w).all():
                continue
            side = 0
            if cfg.variant in ('both', 'A'):
                if (D[i - 5:i - 1] < 0).all() and (D[i - 1:i + 1] > 0).all():
                    side = 1
                elif (D[i - 5:i - 1] > 0).all() and (D[i - 1:i + 1] < 0).all():
                    side = -1
            if not side and cfg.variant in ('both', 'B'):
                dw = np.diff(D[i - 6:i + 1])
                if (w < 0).all() and (dw > 0).all() and D[i] > -cfg.band_pct / 100 * cv[i]:
                    side = 1
                elif (w > 0).all() and (dw < 0).all() and D[i] < cfg.band_pct / 100 * cv[i]:
                    side = -1
            if not side:
                continue
            ep, et = fc.price_at(g, ct)
            if ep is None:
                continue
            stop, tgt, best = ep * (1 - side * cfg.sl_pct / 100), ep * (1 + side * cfg.target_pct / 100), 0.0
            out = None
            ww = g[(g.index >= et) & (g.index < t_sq)]
            for t, o, h, l in zip(ww.index, ww.Open.values, ww.High.values, ww.Low.values):
                fill = ep if t == et else o
                if (l <= stop) if side > 0 else (h >= stop):
                    out = (t, min(stop, fill) if side > 0 else max(stop, fill), 'bracket stop'); break
                if t != et and ((h >= tgt) if side > 0 else (l <= tgt)):
                    out = (t, max(tgt, o) if side > 0 else min(tgt, o), 'bracket target'); break
                gain = (h - ep) if side > 0 else (ep - l)
                if gain >= best + step:
                    mv = np.floor((gain - best) / step) * step
                    best += mv
                    stop += side * mv
                    if (l <= stop) if side > 0 else (h >= stop):
                        out = (t, stop, 'bracket stop'); break
            if out is None:
                out = fc.exit_scan(g, t_sq, side, None, None, t_sq, time_why='square-off 14:58')
            trades.append(fc.trade_row(CHARGES, et, out[0], side, ep, out[1], out[2], qty))
            pnl = (out[1] - ep) * side * qty
            lost += max(0.0, -pnl) if pnl < 0 else 0.0
            lost -= max(0.0, pnl)
            lost = max(lost, 0.0)
            free = out[0] + pd.Timedelta(seconds=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
