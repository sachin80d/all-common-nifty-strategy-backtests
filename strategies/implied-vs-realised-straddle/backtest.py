"""Volatility risk premium: ATM IV minus 21-day realised vol — NIFTY monthly straddle, positional.

Rules (defaults in strategy.json):
    Gap   : at ENTRY_TIME (15:15), ATM IV of the nearest monthly with ≥ MIN_DTE (5) days (mean of the ATM call /
            put Black-76 IVs) minus the RV_WINDOW (21)-day close-to-close realised vol of the future (annualised).
    Entry : when flat — gap ≥ +GAP_VOL_PTS (5): sell the ATM call and put (USE_WINGS: and buy the WING_DELTA 0.10
            call and put); gap ≤ −5: buy the ATM call and put. 1 each.
    Stop  : short — the position costs SHORT_SL_MULT (1.5) × the net credit; long — SL_LONG_PCT (30) % of the
            debit (pos_options.walk on 1-min bars, realistic fills).
    Exits : at 15:15 each day: a short once the gap ≤ 0, a long once ≥ 0 ("gap closed"); after MAX_DAYS (10)
            sessions held, or EXIT_DAYS_BEFORE (2) sessions before expiry.

Options: far_month.py (options lake / Dhan MONTH/1, Black-76 estimates for strikes without a print — the 0.10
wings are usually estimated).

    python backtest.py 2021-10-01 2026-09-30
"""
import datetime
import math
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
from greeks import b76_iv, years_to           # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'vrp_atm_iv_minus_realised_vol_gap'
    entry_time: str = os.environ.get('ENTRY_TIME', '15:15')
    gap_vol_pts: float = float(os.environ.get('GAP_VOL_PTS', 5))
    rv_window: int = int(os.environ.get('RV_WINDOW', 21))
    min_dte: int = int(os.environ.get('MIN_DTE', 5))
    use_wings: bool = os.environ.get('USE_WINGS', '1') != '0'
    wing_delta: float = float(os.environ.get('WING_DELTA', 0.1))
    short_sl_mult: float = float(os.environ.get('SHORT_SL_MULT', 1.5))
    sl_long_pct: float = float(os.environ.get('SL_LONG_PCT', 30))
    max_days: int = int(os.environ.get('MAX_DAYS', 10))
    exit_days_before: int = int(os.environ.get('EXIT_DAYS_BEFORE', 2))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def atm_iv(d, E, ts):
    ch = fm.chain_day(d, E)
    if ch.empty:
        return np.nan, None, None
    ms = fm.minute_state(ch, d, E)
    t = ts - pd.Timedelta(minutes=1)
    if t not in ms.index or not np.isfinite(ms.F.get(t, np.nan)):
        return np.nan, None, None
    F = float(ms.F[t])
    k = int(round(F / 50) * 50)
    v = []
    for typ in ('CE', 'PE'):
        p, _ = fm.quote(d, E, k, typ, t)
        if p:
            v.append(b76_iv(F, k, years_to(ts, E), p, typ))
    v = [x for x in v if np.isfinite(x)]
    return (float(np.mean(v)) * 100 if v else np.nan), k, F


def run_period(cfg, start, end):
    days = fm.trading_days(start - datetime.timedelta(days=60), end + datetime.timedelta(days=45))
    fm.setup(days)
    adj, _ = fc.load_adjusted()
    dc = adj.groupby(adj.index.date).Close.last()
    rv = np.log(dc).diff().rolling(cfg.rv_window).std() * math.sqrt(252) * 100
    monthly = fm.monthly_expiries(days)
    wd = [d for d in days if d.weekday() < 5]
    trades, i = [], 0
    while i < len(wd):
        d = wd[i]
        if d < start or d > end:
            i += 1; continue
        E = next((m for m in monthly if (m - d).days >= cfg.min_dte), None)
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        iv, k, F = atm_iv(d, E, ts)
        gap = iv - rv.get(d, np.nan)
        if not np.isfinite(gap) or abs(gap) < cfg.gap_vol_pts:
            i += 1; continue
        side = -1 if gap > 0 else 1
        p = po.prefix(E)
        legs = {'C': (f'{p}{k}CE', side), 'P': (f'{p}{k}PE', side)}
        if side < 0 and cfg.use_wings:
            for n, typ in (('WC', 'CE'), ('WP', 'PE')):
                K, _, _ = fm.strike_for_delta(d, E, ts, cfg.wing_delta, typ)
                if K:
                    legs[n] = (f'{p}{K}{typ}', 1)
        entry = {}
        for n, (s, _) in legs.items():
            entry[n], _ = fm.quote(d, E, int(s[len(p):-2]), s[-2:], ts)
        if None in entry.values():
            i += 1; continue
        val0 = sum(-sg * entry[n] for n, (_, sg) in legs.items())          # cost to close (> 0 net short)
        stop = val0 * cfg.short_sl_mult if side < 0 else val0 * (1 - cfg.sl_long_pct / 100)
        last_ok = [x for x in wd if x <= E]
        x_cap = last_ok[max(0, len(last_ok) - 1 - cfg.exit_days_before)]
        out, j = None, i + 1
        held = 0
        while j < len(wd) and out is None:
            x = wd[j]
            held += 1
            t_from = ts if j == i + 1 else pd.Timestamp(f'{x} 09:15')
            t_to = pd.Timestamp(f'{x} {cfg.entry_time}')
            r = po.walk(legs, entry, max(t_from, pd.Timestamp(f'{x} 09:15')), t_to,
                        stop_value=stop if side < 0 else None, target_value=stop if side > 0 else None)
            if r is None:
                break
            if r['reason'] != 'time':
                out = (r, 'stop'); break
            g2, _, _ = atm_iv(x, E, t_to)
            g2 = g2 - rv.get(x, np.nan)
            if np.isfinite(g2) and ((side < 0 and g2 <= 0) or (side > 0 and g2 >= 0)):
                out = (r, 'gap closed')
            elif x >= x_cap:
                out = (r, 'pre-expiry exit')
            elif held >= cfg.max_days:
                out = (r, f'{cfg.max_days}-day exit')
            j += 1
        if out is None:
            i += 1; continue
        r, why = out
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum(sg * (r['exit_px'][n] - entry[n]) for n, (_, sg) in legs.items()) * qty
        sell = sum(entry[n] if sg < 0 else r['exit_px'][n] for n, (_, sg) in legs.items()) * qty
        buy = sum(r['exit_px'][n] if sg < 0 else entry[n] for n, (_, sg) in legs.items()) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=2 * len(legs), qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='short' if side < 0 else 'long', exit_reason=why,
                           expiry=E, strike=k, gap=round(gap, 2), qty=qty, orders=2 * len(legs), entry_px=round(val0, 2),
                           exit_px=round(sum(-sg * r['exit_px'][n] for n, (_, sg) in legs.items()), 2),
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2),
                           margin=140_000 if side < 0 else round(val0 * qty)))
        i = wd.index(r['exit_ts'].date()) if r['exit_ts'].date() in wd else j
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
