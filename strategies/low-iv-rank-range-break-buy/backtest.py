"""IV-rank-gated opening-range option buy — NIFTY intraday.

Rules (defaults in strategy.json):
    IV    : one ATM IV a day at the end of the OR_MINUTES (15) opening range — mean of the ATM call / put Black-76
            IVs of the nearest expiry with ≥ IV_MIN_DTE (2) days.
    Gate  : GATE ivr — IV rank over the previous ≤ LOOKBACK_DAYS (252) readings below IVR_BUY_MAX (30) (needs
            MIN_IV_DAYS 20); 'ivp' / 'off' also available. VIX_GATE off. (EVENT_DAYS: only Budget days are known.)
    Entry : after the 09:15-09:30 range of NIFTY_F1, the first minute above its high buys the ATM call, below its low
            the ATM put, nearest expiry with ≥ MIN_DTE (1) day; up to LAST_ENTRY (13:30); one trade a day. Option
            price: the close of the breakout minute.
    Exits : SL_PCT (30) % / TARGET_PCT (60) % of the premium; EXIT_TIME 15:15.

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
from greeks import b76_iv, years_to           # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)
BUDGET_DAYS = {datetime.date(*x) for x in [(2022, 2, 1), (2023, 2, 1), (2024, 2, 1), (2024, 7, 23), (2025, 2, 1), (2026, 2, 1)]}


@dataclass
class Config:
    name: str = 'iv_rank_gated_option_buying_filter'
    gate: str = os.environ.get('GATE', 'ivr')
    ivr_buy_max: float = float(os.environ.get('IVR_BUY_MAX', 30))
    lookback_days: int = int(os.environ.get('LOOKBACK_DAYS', 252))
    min_iv_days: int = int(os.environ.get('MIN_IV_DAYS', 20))
    iv_min_dte: int = int(os.environ.get('IV_MIN_DTE', 2))
    or_minutes: int = int(os.environ.get('OR_MINUTES', 15))
    last_entry: str = os.environ.get('LAST_ENTRY', '13:30')
    min_dte: int = int(os.environ.get('MIN_DTE', 1))
    sl_pct: float = float(os.environ.get('SL_PCT', 30))
    target_pct: float = float(os.environ.get('TARGET_PCT', 60))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    hist, trades = [], []
    for d in io.sessions(start - datetime.timedelta(days=400), end):
        t_or = pd.Timestamp(f'{d} 09:15') + pd.Timedelta(minutes=cfg.or_minutes)
        dv = io.Day(d, min_dte=cfg.iv_min_dte)
        iv = np.nan
        if dv.ok:
            F, k = dv.fwd(t_or), dv.atm(t_or)
            if F:
                T = years_to(t_or, dv.expiry)
                v = [b76_iv(F, k, T, p, t) for t in ('CE', 'PE') for p in [dv.at(dv.sym(k, t), t_or - pd.Timedelta(minutes=1), 'Close')] if p]
                v = [x for x in v if np.isfinite(x)]
                iv = float(np.mean(v)) if v else np.nan
        prev = [x for x in hist[-cfg.lookback_days:] if np.isfinite(x)]
        hist.append(iv)
        if d < start or d in BUDGET_DAYS:
            continue
        if cfg.gate != 'off':
            if len(prev) < cfg.min_iv_days or not np.isfinite(iv):
                continue
            rank = (iv - min(prev)) / (max(prev) - min(prev)) * 100 if max(prev) > min(prev) else 50
            pctl = 100 * np.mean(np.array(prev) < iv)
            if (rank if cfg.gate == 'ivr' else pctl) >= cfg.ivr_buy_max:
                continue
        g = f1[f1.index.date == d]
        r = g[g.index < t_or]
        if r.empty:
            continue
        hi, lo = r.High.max(), r.Low.min()
        w = g[(g.index >= t_or) & (g.index <= pd.Timestamp(f'{d} {cfg.last_entry}'))]
        br = w[(w.High > hi) | (w.Low < lo)]
        if br.empty:
            continue
        ts = br.index[0]
        typ = 'CE' if br.High.iloc[0] > hi else 'PE'
        day = io.Day(d, min_dte=cfg.min_dte)
        k = day.atm(ts) if day.ok else None
        if k is None:
            continue
        s = day.sym(k, typ)
        b = day.bars(s)
        e = b[b.index == ts]
        if e.empty:
            continue
        e = float(e.Close.iloc[0])
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        st = io.long_leg_exit(b, e, ts + pd.Timedelta(minutes=1), t_end, e * (1 - cfg.sl_pct / 100))
        a = b[(b.index > ts) & (b.index < t_end)]
        h = a[a.High >= e * (1 + cfg.target_pct / 100)]
        tg = (max(e * (1 + cfg.target_pct / 100), float(h.Open.iloc[0])), h.index[0]) if len(h) else None
        if st and (tg is None or st[1] <= tg[1]):
            xp, xt, why = st[0], st[1], 'stop'
        elif tg:
            xp, xt, why = tg[0], tg[1], 'target'
        else:
            xp, xt, why = io.price_at_or_before(b, t_end), t_end, 'time'
        qty = fc.lot(d, cfg.lot_mode)
        gross = (xp - e) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='long', exit_reason=why, symbol=s, qty=qty, orders=2,
                           entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                           taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
