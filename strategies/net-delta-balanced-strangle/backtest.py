"""Delta-neutral 0.30-delta strangle with net-delta rebalancing — NIFTY intraday.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (09:22) sell the call and put of the nearest expiry with |delta| nearest SHORT_DELTA (0.30).
    Adjust: each minute, net delta = −(call delta) − (put delta); when |net| > DELTA_BAND (0.15) the profitable short
            is bought back and re-sold at the strike whose |delta| is nearest the other short's (capped at 0.50, never
            crossing it); ≤ MAX_ADJUSTMENTS (4) a day. Deltas: Black-76 on the minute's parity forward, from each
            option's own close.
    Exits : combined MTM loss of MTM_SL_PCT (30) % of the entry credit, profit of MTM_TARGET_PCT (60) % (read at each
            minute's close, filled at the level); EXIT_TIME (15:11).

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
from greeks import b76_delta, years_to        # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'delta_neutral_30d_strangle_net_delta_rebalance'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:22')
    short_delta: float = float(os.environ.get('SHORT_DELTA', 0.3))
    delta_band: float = float(os.environ.get('DELTA_BAND', 0.15))
    max_adjustments: int = int(os.environ.get('MAX_ADJUSTMENTS', 4))
    mtm_sl_pct: float = float(os.environ.get('MTM_SL_PCT', 30))
    mtm_target_pct: float = float(os.environ.get('MTM_TARGET_PCT', 60))
    exit_time: str = os.environ.get('EXIT_TIME', '15:11')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def deltas(day, t, F, T, typ):
    """{strike: |delta|} of OTM options of typ from the closes of bar t."""
    if t not in day.close.index:
        return {}
    row = day.close.loc[t]
    out = {}
    for s, p in row.items():
        if s.endswith(typ) and p == p and p > 0:
            k = int(s[len(day.p):-2])
            dl = abs(b76_delta(F, k, T, p, typ))
            if np.isfinite(dl):
                out[k] = dl
    return out


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok:
            continue
        t0, t_end = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        fs = day.fwd_series()
        tb = t0 - pd.Timedelta(minutes=1)
        if tb not in fs.index or not np.isfinite(fs[tb]):
            continue
        T0 = years_to(t0, day.expiry)
        legs = {}
        for typ in ('CE', 'PE'):
            ds = {k: v for k, v in deltas(day, tb, fs[tb], T0, typ).items() if (k > fs[tb] if typ == 'CE' else k < fs[tb])}
            if not ds:
                break
            k = min(ds, key=lambda x: abs(ds[x] - cfg.short_delta))
            e = day.at(day.sym(k, typ), t0)
            if e is None:
                break
            legs[typ] = [k, e]
        if len(legs) < 2:
            continue
        C0 = legs['CE'][1] + legs['PE'][1]
        realized, sold, bought, adj, out = 0.0, C0, 0.0, 0, None
        idx = pd.date_range(t0, t_end - pd.Timedelta(minutes=1), freq='1min')
        for ts in idx:
            px = {}
            for typ, (k, e) in legs.items():
                b = day.close.get(day.sym(k, typ))
                v = b[b.index <= ts].dropna() if b is not None else None
                px[typ] = float(v.iloc[-1]) if v is not None and len(v) else e
            pnl = realized + sum(legs[t][1] - px[t] for t in legs)
            if pnl <= -cfg.mtm_sl_pct / 100 * C0:
                out = (ts, -cfg.mtm_sl_pct / 100 * C0, 'MTM stop'); break
            if pnl >= cfg.mtm_target_pct / 100 * C0:
                out = (ts, cfg.mtm_target_pct / 100 * C0, 'MTM target'); break
            if adj >= cfg.max_adjustments or ts not in fs.index or not np.isfinite(fs[ts]):
                continue
            F, T = fs[ts], years_to(ts + pd.Timedelta(minutes=1), day.expiry)
            dc = abs(b76_delta(F, legs['CE'][0], T, px['CE'], 'CE'))
            dp = abs(b76_delta(F, legs['PE'][0], T, px['PE'], 'PE'))
            if not (np.isfinite(dc) and np.isfinite(dp)) or abs(dp - dc) <= cfg.delta_band:
                continue
            roll, other_d = ('CE', dp) if dc < dp else ('PE', dc)                # the profitable short is the smaller delta
            target = min(other_d, 0.5)
            ds = deltas(day, ts, F, T, roll)
            okk = [k for k in ds if (k >= legs['PE'][0] if roll == 'CE' else k <= legs['CE'][0])]
            if not okk:
                continue
            k2 = min(okk, key=lambda x: abs(ds[x] - target))
            tn = ts + pd.Timedelta(minutes=1)
            xo = day.at(day.sym(legs[roll][0], roll), tn) or px[roll]
            e2 = day.at(day.sym(k2, roll), tn)
            if e2 is None:
                continue
            realized += legs[roll][1] - xo
            bought += xo
            sold += e2
            legs[roll] = [k2, e2]
            adj += 1
        if out is None:
            x = {t: io.price_at_or_before(day.bars(day.sym(k, t)), t_end) or e for t, (k, e) in legs.items()}
            pnl = realized + sum(legs[t][1] - x[t] for t in legs)
            out = (t_end, pnl, 'time')
        xt, pnl, why = out
        qty = fc.lot(d, cfg.lot_mode)
        gross = pnl * qty
        buy = bought + sum(legs[t][1] for t in legs) - (pnl - realized)
        brk, tax, slip = trade_costs(CHARGES, d, sell=sold * qty, buy=buy * qty, orders=4 + 2 * adj, qty=qty)
        trades.append(dict(date=d, entry_time=t0, exit_time=xt, side='short', exit_reason=why, adjustments=adj, qty=qty, orders=4 + 2 * adj,
                           entry_px=round(C0, 2), exit_px=round(C0 - pnl, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                           taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
