"""Low IV-percentile long straddle — NIFTY, second-nearest expiry, positional.

Rules (defaults in strategy.json):
    IV    : one ATM IV a day at SCAN_TIME (15:15): mean of the ATM call / put Black-76 IVs of the nearest expiry with ≥ IV_MIN_DTE
            (7) days. IVP = % of the previous LOOKBACK_DAYS (252) readings below today's (needs MIN_IV_DAYS 40; history from a year
            before the window).
    Entry : when flat, at 15:15 on a day with IVP ≤ IVP_MAX (20): buy the ATM call and put of the SECOND-nearest listed expiry,
            if it has more than EXIT_DTE (3) sessions left. VIX_GATE off.
    Exits : straddle down SL_PCT (30) % or up TGT_PCT (40) % of the debit (pos_options.walk), or IVP back above IVP_EXIT (50)
            (checked at 15:15 daily); else EXIT_TIME (15:15) EXIT_DTE (3) sessions before its expiry.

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
from greeks import b76_iv, years_to           # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'low_ivp_long_volatility_debit'
    scan_time: str = os.environ.get('SCAN_TIME', '15:15')
    ivp_max: float = float(os.environ.get('IVP_MAX', 20))
    ivp_exit: float = float(os.environ.get('IVP_EXIT', 50))
    lookback_days: int = int(os.environ.get('LOOKBACK_DAYS', 252))
    min_iv_days: int = int(os.environ.get('MIN_IV_DAYS', 40))
    iv_min_dte: int = int(os.environ.get('IV_MIN_DTE', 7))
    sl_pct: float = float(os.environ.get('SL_PCT', 30))
    tgt_pct: float = float(os.environ.get('TGT_PCT', 40))
    exit_dte: int = int(os.environ.get('EXIT_DTE', 3))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def atm_iv(d, ts, min_dte):
    day = io.Day(d, min_dte=min_dte)
    if not day.ok:
        return np.nan
    F, k = day.fwd(ts), day.atm(ts)
    if F is None:
        return np.nan
    v = [b76_iv(F, k, years_to(ts, day.expiry), p, t) for t in ('CE', 'PE') for p in [day.at(day.sym(k, t), ts - pd.Timedelta(minutes=1), 'Close')] if p]
    v = [x for x in v if np.isfinite(x)]
    return float(np.mean(v)) if v else np.nan


def run_period(cfg, start, end):
    days = io.sessions(start - datetime.timedelta(days=400), end + datetime.timedelta(days=20))
    ivs = {}
    trades, k = [], 0
    ivp = lambda d: (100 * np.mean(np.array(h) < ivs[d]) if (h := [v for x, v in ivs.items() if x < d and np.isfinite(v)][-cfg.lookback_days:])
                     and len(h) >= cfg.min_iv_days and np.isfinite(ivs[d]) else np.nan)
    for d in days:
        ivs[d] = atm_iv(d, pd.Timestamp(f'{d} {cfg.scan_time}'), cfg.iv_min_dte)
    wd = [d for d in days if d >= start]
    while k < len(wd):
        d = wd[k]
        if d > end:
            break
        p = ivp(d)
        labs = io.lx().get(d, [])
        if not np.isfinite(p) or p > cfg.ivp_max or len(labs) < 2:
            k += 1; continue
        lab = labs[1]
        xd_all = [x for x in days if x <= io.last_session(lab)]
        if len(xd_all) <= cfg.exit_dte or xd_all[-1 - cfg.exit_dte] <= d:
            k += 1; continue
        x_cap = xd_all[-1 - cfg.exit_dte]
        ts = pd.Timestamp(f'{d} {cfg.scan_time}')
        day = io.Day(d, label=lab)
        kk = day.atm(ts) if day.ok else None
        if kk is None:
            k += 1; continue
        legs = {'C': (day.sym(kk, 'CE'), 1), 'P': (day.sym(kk, 'PE'), 1)}
        entry = {n: day.at(s, ts) for n, (s, _) in legs.items()}
        if None in entry.values():
            k += 1; continue
        D = sum(entry.values())
        out, j = None, k + 1
        while j < len(wd) and wd[j] <= x_cap:
            x = wd[j]
            r = po.walk(legs, entry, ts if j == k + 1 else pd.Timestamp(f'{x} 09:15'), pd.Timestamp(f'{x} {cfg.exit_time}'),
                        stop_value=-D * (1 - cfg.sl_pct / 100), target_value=-D * (1 + cfg.tgt_pct / 100))
            if r is None:
                break
            if r['reason'] == 'stop':
                out = (r, 'stop'); break
            if r['reason'] == 'target':
                out = (r, 'target'); break
            if np.isfinite(ivp(x)) and ivp(x) > cfg.ivp_exit:
                out = (r, 'target'); break
            if x == x_cap:
                out = (r, f'{cfg.exit_dte} sessions to expiry'); break
            j += 1
        if out is None:
            k += 1; continue
        r, why = out
        X = sum(r['exit_px'].values())
        qty = fc.lot(d, cfg.lot_mode)
        gross = (X - D) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=X * qty, buy=D * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='long', exit_reason=why, strike=kk, expiry=io.last_session(lab),
                           ivp=round(p, 1), qty=qty, orders=4, entry_px=round(D, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2),
                           slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(D * qty)))
        k = wd.index(r['exit_ts'].date()) + 1 if r['exit_ts'].date() in wd else j + 1
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
