"""Expiry day, an hour before the close: fade a 0.3% 15-minute move with a near-ATM option buy — NIFTY weekly options.

Rules (defaults in strategy.json): only on the nearest weekly's last session. At CHECK_BEFORE_CLOSE (60) minutes
before 15:30 (14:30; the 15:40 close from Aug 2026 is not in our data), the near-month future's move over the previous LOOKBACK_MIN (15)
minutes (open of 14:30 vs open of 14:15): > +MOVE_TH_PCT (0.3) % → buy the expiring put whose strike is nearest (forward − STRIKE_SHIFT
10); < −0.3 % → buy the call nearest (forward + 10); 1 lot at 14:30. Stop SL_PCT (40) % below entry, target TARGET_MULT (2) × entry (the
level, or the worse / better open); exit EXIT_BEFORE_CLOSE (5) minutes before the close (15:25).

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
    name: str = 'expiry_day_last_15min_momentum_fade_buy'
    check_before_close: int = int(os.environ.get('CHECK_BEFORE_CLOSE', 60))
    lookback_min: int = int(os.environ.get('LOOKBACK_MIN', 15))
    move_th_pct: float = float(os.environ.get('MOVE_TH_PCT', 0.3))
    strike_shift: int = int(os.environ.get('STRIKE_SHIFT', 10))
    sl_pct: float = float(os.environ.get('SL_PCT', 40))
    target_mult: float = float(os.environ.get('TARGET_MULT', 2.0))
    exit_before_close: int = int(os.environ.get('EXIT_BEFORE_CLOSE', 5))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok or day.expiry != d:
            continue
        close = pd.Timestamp(f'{d} 15:30')
        ts = close - pd.Timedelta(minutes=cfg.check_before_close)
        g = f1[f1.index.date == d]
        a, _ = fc.price_at(g, ts - pd.Timedelta(minutes=cfg.lookback_min))
        b, _ = fc.price_at(g, ts)
        if a is None or b is None:
            continue
        mv = (b / a - 1) * 100
        if abs(mv) <= cfg.move_th_pct:
            continue
        F = day.fwd(ts)
        if F is None:
            continue
        typ = 'PE' if mv > 0 else 'CE'
        K = min(day.strikes, key=lambda k: abs(k - (F - cfg.strike_shift if typ == 'PE' else F + cfg.strike_shift)))
        s = day.sym(K, typ)
        e = day.at(s, ts)
        if not e:
            continue
        bb = day.bars(s)
        t_end = close - pd.Timedelta(minutes=cfg.exit_before_close)
        stop, tgt = e * (1 - cfg.sl_pct / 100), e * cfg.target_mult
        out = None
        for t, o, h, l in zip(*[bb[(bb.index >= ts) & (bb.index < t_end)][c].values if c else bb[(bb.index >= ts) & (bb.index < t_end)].index for c in (None, 'Open', 'High', 'Low')]):
            if l <= stop:
                out = (t, stop if t == ts else min(stop, o), 'stop'); break
            if t != ts and h >= tgt:
                out = (t, max(tgt, o), 'target'); break
        if out is None:
            px = io.price_at_or_before(bb, t_end)
            if px is None:
                continue
            out = (t_end, px, 'time')
        qty = fc.lot(d, cfg.lot_mode)
        gross = (out[1] - e) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=out[1] * qty, buy=e * qty, orders=2, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=out[0], side='long', exit_reason=out[2], symbol=s, move_pct=round(mv, 3), qty=qty,
                           orders=2, entry_px=round(e, 2), exit_px=round(out[1], 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                           taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
