"""Intraday "Batman": a call 1x3 and a put 1x3 ratio spread around ATM, rupee stop and a 50% profit lock — NIFTY weekly options.

Rules (defaults in strategy.json): at ENTRY_TIME (10:00) on the nearest weekly: buy 1 ATM call and 1 ATM put (strike
nearest the parity forward), sell RATIO (3) calls SHORT_OFFSET (3) strikes above and 3 puts 3 strikes below; 1 base lot. P&L marked on
each minute's open (all legs): ≤ −SL_PER_LOT (3,000) per base lot → close ('strategy SL'); once it has reached LOCK_AT_PER_LOT (2,000), the
floor is TRAIL_LOCK_PCT (50) % of the best P&L seen, closed when P&L falls to it ('trail lock'). Exits fill at those opens. EXIT_TIME
15:15. One trade a day.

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
    name: str = 'intraday_batman_double_1x3_ratio_1000'
    entry_time: str = os.environ.get('ENTRY_TIME', '10:00')
    short_offset: int = int(os.environ.get('SHORT_OFFSET', 3))
    ratio: int = int(os.environ.get('RATIO', 3))
    sl_per_lot: float = float(os.environ.get('SL_PER_LOT', 3000))
    lock_at_per_lot: float = float(os.environ.get('LOCK_AT_PER_LOT', 2000))
    trail_lock_pct: float = float(os.environ.get('TRAIL_LOCK_PCT', 50))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok:
            continue
        ts, t_end = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        K = day.atm(ts)
        if K is None:
            continue
        i = day.strikes.index(K)
        if i - cfg.short_offset < 0 or i + cfg.short_offset >= len(day.strikes):
            continue
        pos = {day.sym(K, 'CE'): 1, day.sym(K, 'PE'): 1, day.sym(day.strikes[i + cfg.short_offset], 'CE'): -cfg.ratio,
               day.sym(day.strikes[i - cfg.short_offset], 'PE'): -cfg.ratio}
        ent = {s: day.at(s, ts) for s in pos}
        if any(not v for v in ent.values()):
            continue
        qty = fc.lot(d, cfg.lot_mode)
        op = day.open.reindex(columns=list(pos)).ffill()
        op = op[(op.index > ts) & (op.index < t_end)]
        best, out = -np.inf, None
        for t, row in zip(op.index, op.values):
            if not np.isfinite(row).all():
                continue
            pnl = sum(n * (p - ent[s]) for (s, n), p in zip(pos.items(), row)) * qty
            best = max(best, pnl)
            if pnl <= -cfg.sl_per_lot:
                out = (t, dict(zip(pos, row)), 'strategy SL'); break
            if best >= cfg.lock_at_per_lot and pnl <= cfg.trail_lock_pct / 100 * best:
                out = (t, dict(zip(pos, row)), 'trail lock'); break
        if out is None:
            px = {s: io.price_at_or_before(day.bars(s), t_end) for s in pos}
            if any(v is None for v in px.values()):
                continue
            out = (t_end, px, 'time')
        x = out[1]
        gross = sum(n * (x[s] - ent[s]) for s, n in pos.items()) * qty
        sell = sum((-n * ent[s]) if n < 0 else n * x[s] for s, n in pos.items()) * qty
        buy = sum((-n * x[s]) if n < 0 else n * ent[s] for s, n in pos.items()) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=8, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=out[0], side='ratio', exit_reason=out[2], atm=K, qty=qty, orders=8,
                           entry_px=round(sum(-n * ent[s] for s, n in pos.items()), 2), exit_px=round(sum(-n * x[s] for s, n in pos.items()), 2),
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2),
                           margin=200_000))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
