"""Straddle with rupee MTM target / stop and lock-and-trail — NIFTY intraday.

Rules (defaults in strategy.json; rupee levels per lot):
    Entry : ENTRY_TIME (11:45) sell the call STRIKES_OTM (0) strikes above ATM and the put below — the ATM
            straddle — nearest weekly, 1 each.
    Exits : MTM ≥ TARGET_PER_LOT (₹1,000) → target; MTM ≤ −STOP_PER_LOT (₹250) → stop. USE_LOCK_TRAIL: once MTM
            has reached LOCK_TRIGGER_PER_LOT (₹500), ₹150 is locked (exit if MTM falls back to it); each further
            ₹200 of best MTM raises the lock by ₹100. EXIT_TIME 15:15. Both legs close together.
MTM is read at each minute's open and close (the two legs' highs are not simultaneous); exits fill at
the level, or at the open when it already gapped past it.

    python backtest.py 2021-10-01 2026-09-30
"""
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import intra_options as io                    # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'straddle_mtm_rupee_target_stop_lock_trail'
    entry_time: str = os.environ.get('ENTRY_TIME', '11:45')
    strikes_otm: int = int(os.environ.get('STRIKES_OTM', 0))
    target_per_lot: float = float(os.environ.get('TARGET_PER_LOT', 1000))
    stop_per_lot: float = float(os.environ.get('STOP_PER_LOT', 250))
    use_lock_trail: bool = os.environ.get('USE_LOCK_TRAIL', '1') != '0'
    lock_trigger_per_lot: float = float(os.environ.get('LOCK_TRIGGER_PER_LOT', 500))
    lock_per_lot: float = float(os.environ.get('LOCK_PER_LOT', 150))
    trail_step_per_lot: float = float(os.environ.get('TRAIL_STEP_PER_LOT', 200))
    trail_lock_per_lot: float = float(os.environ.get('TRAIL_LOCK_PER_LOT', 100))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        t0, t_end = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        k = day.atm(t0) if day.ok else None
        if k is None:
            continue
        off = cfg.strikes_otm * 50
        s = {'CE': day.sym(k + off, 'CE'), 'PE': day.sym(k - off, 'PE')}
        e = {c: day.at(s[c], t0) for c in s}
        if None in e.values():
            continue
        qty = fc.lot(d, cfg.lot_mode)
        C = sum(e.values())
        idx = pd.date_range(t0, t_end - pd.Timedelta(minutes=1), freq='1min')
        cols = {c: day.bars(s[c]).reindex(idx).ffill().fillna(e[c]) for c in s}
        tgt, stp = cfg.target_per_lot, -cfg.stop_per_lot              # rupees per lot (1 lot)
        best, lock, out = -np.inf, None, None
        for i, ts in enumerate(idx):
            for f in ('Open', 'Close'):
                m = (C - sum(cols[c][f].iloc[i] for c in s)) * qty
                level = None
                if m >= tgt:
                    out = (ts, tgt if f == 'Close' else m, 'target'); break
                if m <= stp:
                    out = (ts, stp if f == 'Close' else m, 'stop'); break
                if lock is not None and m <= lock:
                    out = (ts, lock if f == 'Close' else m, 'lock and trail'); break
                best = max(best, m)
                if cfg.use_lock_trail and best >= cfg.lock_trigger_per_lot:
                    lock = cfg.lock_per_lot + int((best - cfg.lock_trigger_per_lot) // cfg.trail_step_per_lot) * cfg.trail_lock_per_lot
            if out:
                break
        if out is None:
            X = sum(io.price_at_or_before(day.bars(s[c]), t_end) or e[c] for c in s)
            out = (t_end, (C - X) * qty, 'time')
        xt, gross, why = out
        X = C - gross / qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=C * qty, buy=X * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=t0, exit_time=xt, side='short', exit_reason=why, strike=k, qty=qty, orders=4,
                           entry_px=round(C, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                           taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
