"""Pivot R1 / S1 break → sell a far-OTM option against it, exits on the future — NIFTY monthly options, intraday.

Rules (defaults in strategy.json): floor pivots from the previous session's NIFTY_F1 H/L/C: PP, R1 = 2PP − L,
S1 = 2PP − H. At each 5-minute mark START_TIME..LAST_ENTRY (09:20..14:30) the future's price (that minute's open) is read; the first time
it is above R1 sell the put OTM_POINTS (500) below the ATM strike (nearest the parity forward), below S1 sell the call 500 above; EXPIRY
monthly — the nearest monthly with ≥ MIN_DTE (1) days left; skipped under MIN_PREMIUM (2). One trade a day. Exits on the future (1-min):
stop — falls to R1 × (1 − SPOT_SL_PCT 0.4 %) (put) / rises to S1 × (1 + 0.4 %) (call); target — 1.2 % (SPOT_TARGET_PCT) in favour from the
broken level; the option is bought back at that minute (the open of the next minute); else EXIT_TIME 15:15.
The monthly comes from the options lake while it is one of the two stored expiries, else from the Dhan far-month lake / Black-76
estimate (far_month.quote; est flagged per trade).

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

import far_month as fm                        # noqa: E402


@dataclass
class Config:
    name: str = 'pivot_r1_s1_breakout_far_otm_option_sell'
    start_time: str = os.environ.get('START_TIME', '09:20')
    last_entry: str = os.environ.get('LAST_ENTRY', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    otm_points: int = int(os.environ.get('OTM_POINTS', 500))
    expiry: str = os.environ.get('EXPIRY', 'monthly')
    min_dte: int = int(os.environ.get('MIN_DTE', 1))
    spot_sl_pct: float = float(os.environ.get('SPOT_SL_PCT', 0.4))
    spot_target_pct: float = float(os.environ.get('SPOT_TARGET_PCT', 1.2))
    min_premium: float = float(os.environ.get('MIN_PREMIUM', 2.0))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    assert cfg.expiry == 'monthly'
    f1 = fc.load('NIFTY_F1')
    f1 = f1[(f1.index.date >= start - datetime.timedelta(days=7)) & (f1.index.date <= end)]
    dd = ta.daily(f1)
    dd.index = dd.index.date
    days = fm.trading_days(start - datetime.timedelta(days=5), end + datetime.timedelta(days=45))
    fm.setup(days)
    mexp = fm.monthly_expiries(days)
    trades = []
    for d, g in f1[f1.index.date >= start].groupby(f1[f1.index.date >= start].index.date):
        prev = dd[dd.index < d]
        if prev.empty:
            continue
        H, L, C = prev.High.iloc[-1], prev.Low.iloc[-1], prev.Close.iloc[-1]
        pp = (H + L + C) / 3
        r1, s1 = 2 * pp - L, 2 * pp - H
        sig = None
        for ts in pd.date_range(f'{d} {cfg.start_time}', f'{d} {cfg.last_entry}', freq='5min'):
            px, _ = fc.price_at(g, ts)
            if px is None:
                continue
            if px > r1:
                sig = (ts, 'PE', r1); break
            if px < s1:
                sig = (ts, 'CE', s1); break
        if sig is None:
            continue
        ts, typ, lvl = sig
        E = next((e for e in mexp if (e - d).days >= cfg.min_dte), None)
        if E is None:
            continue
        ch = fm.chain_day(d, E)
        st = fm.minute_state(ch, d, E) if not ch.empty else None
        F = st.F.get(ts - pd.Timedelta(minutes=1), np.nan) if st is not None else np.nan
        if not np.isfinite(F):
            continue
        atm = int(round(F / 50) * 50)
        K = atm - cfg.otm_points if typ == 'PE' else atm + cfg.otm_points
        e, est_e = fm.quote(d, E, K, typ, ts)
        if e is None or e < cfg.min_premium:
            continue
        side = 1 if typ == 'PE' else -1                    # the future's favourable direction
        stop = lvl * (1 - side * cfg.spot_sl_pct / 100)
        tgt = lvl * (1 + side * cfg.spot_target_pct / 100)
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        xt, _, why = fc.exit_scan(g, ts, side, stop, tgt, t_end, 'index stop', 'index target', 'time')
        xt = min(xt + pd.Timedelta(minutes=1), t_end) if why != 'time' else xt
        x, est_x = fm.quote(d, E, K, typ, xt)
        if x is None:
            continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = (e - x) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=e * qty, buy=x * qty, orders=2, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='short', exit_reason=why, symbol=f'{K}{typ}', expiry=E, qty=qty, orders=2,
                           est=bool(est_e or est_x), entry_px=round(e, 2), exit_px=round(x, 2), gross_pnl=round(gross, 2), slippage=slip,
                           brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
