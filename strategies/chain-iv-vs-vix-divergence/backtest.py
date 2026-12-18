"""Synthetic monthly IV vs India VIX: z-score spread → long / short the ATM monthly straddle — NIFTY options, positional.

Rules (defaults in strategy.json; EXPIRY_KIND monthly): at SNAP_TIME (15:20), synthetic IV = the mean Black-76 IV
of NIFTY monthly options MIN_IV_DTE..MAX_IV_DTE (15..45) calendar days out, strikes MONEYNESS_LO..HI (0.85..1.15) of the forward, calls
and puts (closes of the bar ending 15:20, that expiry's parity forward), winsorised at WINSOR_PCT (5) / 95 %. The stored strikes are what
the lakes hold — the options lake while the monthly is one of its two expiries, else the Dhan far-month lake's ATM ± 3 — so the "surface" is
narrower than the source's. Spread = z(synthetic IV) − z(India VIX close), each over Z_WINDOW (20) sessions (today included). Spread ≥
ENTRY_SIGMA (1.5) → BUY the ATM straddle (50-point strike nearest the parity forward) of the nearest monthly with ≥ MIN_TRADE_DTE (10) days
at ENTRY_TIME (09:20) next session; ≤ −1.5 → SELL it. Exit: 09:20 the session after the spread is back through +EXIT_SIGMA (0.2) (long) /
−0.2 (short), or the close of the MAX_HOLD_DAYS (5)-th session held. The daily synthetic IV is cached in data_cache/synthetic_iv_monthly.csv.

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
from greeks import b76_iv                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)
CACHE = os.path.join(os.path.dirname(HERE), 'data_cache', 'synthetic_iv_monthly.csv')


@dataclass
class Config:
    name: str = 'synthetic_iv_vs_india_vix_zscore_spread'
    z_window: int = int(os.environ.get('Z_WINDOW', 20))
    entry_sigma: float = float(os.environ.get('ENTRY_SIGMA', 1.5))
    exit_sigma: float = float(os.environ.get('EXIT_SIGMA', 0.2))
    max_hold_days: int = int(os.environ.get('MAX_HOLD_DAYS', 5))
    expiry_kind: str = os.environ.get('EXPIRY_KIND', 'monthly')
    min_iv_dte: int = int(os.environ.get('MIN_IV_DTE', 15))
    max_iv_dte: int = int(os.environ.get('MAX_IV_DTE', 45))
    moneyness_lo: float = float(os.environ.get('MONEYNESS_LO', 0.85))
    moneyness_hi: float = float(os.environ.get('MONEYNESS_HI', 1.15))
    winsor_pct: float = float(os.environ.get('WINSOR_PCT', 5))
    snap_time: str = os.environ.get('SNAP_TIME', '15:20')
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    min_trade_dte: int = int(os.environ.get('MIN_TRADE_DTE', 10))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def synth_iv(cfg, d, mexp):
    ts = pd.Timestamp(f'{d} {cfg.snap_time}')
    tb = ts - pd.Timedelta(minutes=1)
    ivs = []
    for E in [e for e in mexp if cfg.min_iv_dte <= (e - d).days <= cfg.max_iv_dte]:
        ch = fm.chain_day(d, E)
        if ch.empty:
            continue
        F = fm.minute_state(ch, d, E).F.get(tb, np.nan)
        if not np.isfinite(F):
            continue
        at = ch[ch.index == tb]
        T = fm.years_left([ts], E)[0]
        for k, t, px in zip(at.strike, at.typ, at.Close):
            if cfg.moneyness_lo <= k / F <= cfg.moneyness_hi and px > 0:
                v = b76_iv(F, k, T, float(px), t)
                if np.isfinite(v):
                    ivs.append(v)
    if len(ivs) < 3:
        return np.nan
    a = np.array(ivs)
    lo, hi = np.percentile(a, [cfg.winsor_pct, 100 - cfg.winsor_pct])
    return float(np.clip(a, lo, hi).mean() * 100)


def run_period(cfg, start, end):
    assert cfg.expiry_kind == 'monthly'
    days = fm.trading_days(start - datetime.timedelta(days=45), end + datetime.timedelta(days=60))
    fm.setup(days)
    mexp = fm.monthly_expiries(days)
    s = pd.read_csv(CACHE, parse_dates=['date']).set_index('date')['iv'] if os.path.exists(CACHE) else pd.Series(dtype=float)
    s.index = pd.to_datetime(s.index).date
    new = {d: synth_iv(cfg, d, mexp) for d in days if d <= end and d not in set(s.index)}
    if new:
        s = pd.concat([s, pd.Series(new)]).sort_index()
        pd.DataFrame({'date': s.index, 'iv': s.values}).to_csv(CACHE, index=False)
    vix = fc.load('INDIAVIX')
    vc = vix.groupby(vix.index.date).Close.last()
    df = pd.DataFrame({'iv': s, 'vix': vc}).dropna()
    z = lambda x: (x - x.rolling(cfg.z_window).mean()) / x.rolling(cfg.z_window).std()
    spread = (z(df.iv) - z(df.vix)).dropna()
    sd = list(spread.index)
    trades, free = [], start
    for i, d in enumerate(sd):
        v = spread.iloc[i]
        if d < max(start, free) or d > end or abs(v) < cfg.entry_sigma or d not in days:
            continue
        side = 1 if v >= cfg.entry_sigma else -1
        k = days.index(d)
        if k + 1 >= len(days):
            break
        e = days[k + 1]
        ts = pd.Timestamp(f'{e} {cfg.entry_time}')
        E = next((x for x in mexp if (x - e).days >= cfg.min_trade_dte), None)
        ch = fm.chain_day(e, E) if E else pd.DataFrame()
        F = fm.minute_state(ch, e, E).F.get(ts - pd.Timedelta(minutes=1), np.nan) if not ch.empty else np.nan
        if not np.isfinite(F):
            continue
        K = int(round(F / 50) * 50)
        ent = {t: fm.quote(e, E, K, t, ts)[0] for t in ('CE', 'PE')}
        if any(x is None for x in ent.values()):
            continue
        last = days[min(k + cfg.max_hold_days, len(days) - 1)]
        xt, why = pd.Timestamp(f'{last} 15:29'), 'max hold'
        for j in range(i + 1, len(sd)):
            x = sd[j]
            if x > last:
                break
            if (side > 0 and spread.iloc[j] <= cfg.exit_sigma) or (side < 0 and spread.iloc[j] >= -cfg.exit_sigma):
                nx = days[days.index(x) + 1] if days.index(x) + 1 < len(days) else None
                if nx and pd.Timestamp(f'{nx} {cfg.entry_time}') < xt:
                    xt, why = pd.Timestamp(f'{nx} {cfg.entry_time}'), 'spread reverted'
                break
        X = {t: fm.quote(xt.date(), E, K, t, xt)[0] for t in ('CE', 'PE')}
        if any(x is None for x in X.values()):
            continue
        qty = fc.lot(e, cfg.lot_mode)
        Ein, Xout = sum(ent.values()), sum(X.values())
        gross = (Xout - Ein) * side * qty
        sell, buy = (Xout, Ein) if side > 0 else (Ein, Xout)
        brk, tax, slip = trade_costs(CHARGES, e, sell=sell * qty, buy=buy * qty, orders=4, qty=qty)
        trades.append(dict(date=e, entry_time=ts, exit_time=xt, side='long' if side > 0 else 'short', exit_reason=why, spread=round(v, 2),
                           expiry=E, strike=K, qty=qty, orders=4, entry_px=round(Ein, 2), exit_px=round(Xout, 2), gross_pnl=round(gross, 2),
                           slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2),
                           margin=round(Ein * qty) if side > 0 else 140_000))
        free = xt.date() + datetime.timedelta(days=1)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period, note='monthly legs partly model-priced (far-month lake / Black-76)')
