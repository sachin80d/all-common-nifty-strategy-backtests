"""Portfolio insurance: monthly 0.20-delta NIFTY puts sized to a ₹50 lakh beta-1 book, VIX-boosted, rolled 5 sessions early.

Rules (defaults in strategy.json): beta_used = PORTFOLIO_BETA (1), × (1 + (VIX − 15) / VIX_BOOST_DIVISOR 50) when
yesterday's India VIX close > VIX_BOOST_THRESHOLD (15). Lots = round(PORTFOLIO_VALUE (5,000,000) × beta_used / (forward × lot × PUT_DELTA
0.2)), ≤ MAX_LOTS (100). At ENTRY_TIME (09:30) buy that many puts of the nearest monthly with more than ROLL_SESSIONS (5) sessions left after
today, strike nearest |delta| 0.2 (far_month.strike_for_delta). Roll: sell them at 09:30 ROLL_SESSIONS sessions before their expiry and buy
next month's one minute later, re-sized. No stop. (The hedge is shown on its own — the portfolio it protects is not in the P&L.)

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
import far_month as fm                        # noqa: E402
import fut_common as fc                       # noqa: E402
import pos_options as po                      # noqa: E402
from greeks import b76_delta                  # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'portfolio_beta_delta_scaled_nifty_put_hedge'
    portfolio_value: float = float(os.environ.get('PORTFOLIO_VALUE', 5000000))
    portfolio_beta: float = float(os.environ.get('PORTFOLIO_BETA', 1.0))
    put_delta: float = float(os.environ.get('PUT_DELTA', 0.2))
    vix_boost_threshold: float = float(os.environ.get('VIX_BOOST_THRESHOLD', 15.0))
    vix_boost_divisor: float = float(os.environ.get('VIX_BOOST_DIVISOR', 50.0))
    roll_sessions: int = int(os.environ.get('ROLL_SESSIONS', 5))
    entry_time: str = os.environ.get('ENTRY_TIME', '09:30')
    max_lots: int = int(os.environ.get('MAX_LOTS', 100))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    days = fm.trading_days(start - datetime.timedelta(days=5), end + datetime.timedelta(days=60))
    fm.setup(days)
    mexp = fm.monthly_expiries(days)
    vix = fc.load('INDIAVIX')
    vc = vix.groupby(vix.index.date).Close.last()
    trades = []
    t = pd.Timestamp(f'{start} {cfg.entry_time}')
    d = next(x for x in days if x >= start)
    t = pd.Timestamp(f'{d} {cfg.entry_time}')
    while d <= end:
        E = next((e for e in mexp if len([x for x in days if d < x <= e]) > cfg.roll_sessions), None)
        if E is None:
            break
        sess_e = [x for x in days if x <= E]
        xd = sess_e[-1 - cfg.roll_sessions]
        K, _, F = fm.strike_for_delta(d, E, t, cfg.put_delta, 'PE')
        if K is None:
            d = days[days.index(d) + 1]; t = pd.Timestamp(f'{d} {cfg.entry_time}'); continue
        pv = vc[vc.index < d]
        beta = cfg.portfolio_beta * ((1 + (pv.iloc[-1] - cfg.vix_boost_threshold) / cfg.vix_boost_divisor) if len(pv) and pv.iloc[-1] > cfg.vix_boost_threshold else 1)
        ls = fc.lot(d, cfg.lot_mode)
        lots = int(min(cfg.max_lots, round(cfg.portfolio_value * beta / (F * ls * cfg.put_delta))))
        e, est_e = fm.quote(d, E, K, 'PE', t)
        tx = pd.Timestamp(f'{xd} {cfg.entry_time}')
        x, est_x = fm.quote(xd, E, K, 'PE', tx) if xd <= end + datetime.timedelta(days=40) else (None, None)
        if lots > 0 and e is not None and x is not None:
            qty = lots * ls
            gross = (x - e) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=x * qty, buy=e * qty, orders=2, qty=qty)
            trades.append(dict(date=d, entry_time=t, exit_time=tx, side='long', exit_reason='roll', symbol=f'{po.prefix(E)}{K}PE', lots=lots, qty=qty,
                               orders=2, est=bool(est_e or est_x), entry_px=round(e, 2), exit_px=round(x, 2), gross_pnl=round(gross, 2),
                               slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
            print(f'    {d} {E} {K}PE x{lots} {e:.1f} → {xd} {x:.1f} gross ₹{gross:,.0f}', flush=True)
        d, t = xd, tx + pd.Timedelta(minutes=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period, note="monthly legs partly model-priced (far-month lake / Black-76)")
