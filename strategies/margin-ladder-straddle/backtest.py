"""ATM short straddle, 5 lots in slices, with a margin-% stop, a two-step profit ladder and a peak trail — NIFTY weekly options, intraday.

Rules (defaults in strategy.json): at ENTRY_TIME (10:05) sell the ATM call and put (strike nearest the parity
forward) of the nearest weekly, LOTS (5) each, in slices: round(30 % of 5) = 2, round(20 % of the rest) = 1, the core 2. BASE =
MARGIN_PER_LOT (180,000) × 5. P&L is marked on each minute's close (both legs), and every exit fills at those closes:
    Stop  : P&L ≤ −SL_PCT (0.6) % of BASE (SL_HOLD_SECS 3 s of persistence → one minute close) → close everything ('margin stop').
    Ladder: once the peak ≥ LADDER1_PCT (0.35) %, a fall of LADDER1_DROP (0.05) % from the peak books slice 1; once ≥ LADDER2_PCT (0.6) %,
            a fall of 0.05 % books slice 2.
    Trail : once the ladder has armed, a fall of TRAIL_DROP_PCT (0.5) % of BASE from the peak closes everything ('peak trail').
    Exit  : EXIT_TIME (14:50). ADJUST_BUY_LEG (off) is not implemented.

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
    name: str = 'atm_straddle_margin_pct_profit_ladder'
    entry_time: str = os.environ.get('ENTRY_TIME', '10:05')
    exit_time: str = os.environ.get('EXIT_TIME', '14:50')
    lots: int = int(os.environ.get('LOTS', 5))
    margin_per_lot: float = float(os.environ.get('MARGIN_PER_LOT', 180000))
    sl_pct: float = float(os.environ.get('SL_PCT', 0.6))
    ladder1_pct: float = float(os.environ.get('LADDER1_PCT', 0.35))
    ladder1_drop: float = float(os.environ.get('LADDER1_DROP', 0.05))
    ladder1_book: float = float(os.environ.get('LADDER1_BOOK', 30))
    ladder2_pct: float = float(os.environ.get('LADDER2_PCT', 0.6))
    ladder2_drop: float = float(os.environ.get('LADDER2_DROP', 0.05))
    ladder2_book: float = float(os.environ.get('LADDER2_BOOK', 20))
    trail_drop_pct: float = float(os.environ.get('TRAIL_DROP_PCT', 0.5))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    base = cfg.margin_per_lot * cfg.lots
    s1 = int(round(cfg.lots * cfg.ladder1_book / 100))
    s2 = int(round((cfg.lots - s1) * cfg.ladder2_book / 100))
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok:
            continue
        ts, t_end = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        K = day.atm(ts)
        if K is None:
            continue
        sc, sp = day.sym(K, 'CE'), day.sym(K, 'PE')
        ec, ep = day.at(sc, ts), day.at(sp, ts)
        if not ec or not ep:
            continue
        ls = fc.lot(d, cfg.lot_mode)
        cl = day.close[[sc, sp]].ffill()
        cl = cl[(cl.index >= ts) & (cl.index < t_end - pd.Timedelta(minutes=1))]
        E = ec + ep
        left, booked, bought, peak, why, xt = cfg.lots, 0.0, 0.0, 0.0, None, None
        st1 = st2 = False
        for t, (c, p) in zip(cl.index, cl.values):
            if not (np.isfinite(c) and np.isfinite(p)):
                continue
            pnl = booked + (E - c - p) * left * ls
            peak = max(peak, pnl)
            if pnl <= -cfg.sl_pct / 100 * base:
                why = 'margin stop'
            elif peak >= cfg.ladder1_pct / 100 * base and pnl <= peak - cfg.trail_drop_pct / 100 * base:
                why = 'peak trail'
            if why:
                booked += (E - c - p) * left * ls; bought += (c + p) * left * ls; left = 0; xt = t + pd.Timedelta(minutes=1); break
            if not st1 and peak >= cfg.ladder1_pct / 100 * base and pnl <= peak - cfg.ladder1_drop / 100 * base and s1:
                booked += (E - c - p) * s1 * ls; bought += (c + p) * s1 * ls; left -= s1; st1 = True
            elif st1 and not st2 and peak >= cfg.ladder2_pct / 100 * base and pnl <= peak - cfg.ladder2_drop / 100 * base and s2:
                booked += (E - c - p) * s2 * ls; bought += (c + p) * s2 * ls; left -= s2; st2 = True
        if left:
            xc, xp = io.price_at_or_before(day.bars(sc), t_end), io.price_at_or_before(day.bars(sp), t_end)
            if xc is None or xp is None:
                continue
            booked += (E - xc - xp) * left * ls; bought += (xc + xp) * left * ls; why, xt = 'time', t_end
        qty = cfg.lots * ls
        orders = 2 * (3 + 1 + int(st1) + int(st2))
        brk, tax, slip = trade_costs(CHARGES, d, sell=E * qty, buy=bought, orders=orders, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='short', exit_reason=why, strike=K, qty=qty, orders=orders,
                           ladder1=st1, ladder2=st2, entry_px=round(E, 2), exit_px=round(bought / qty, 2), gross_pnl=round(booked, 2),
                           slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(booked - slip - brk - tax, 2), margin=round(base)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
