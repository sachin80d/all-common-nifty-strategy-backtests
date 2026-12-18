"""Weekly 0.10-delta short strangle, combined stop, shift out — NIFTY, held to expiry.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (09:30) on each weekly cycle's first session (the first session whose nearest expiry
            is ≥ MIN_ENTRY_DTE 3 days away and not yet traded): sell the call and put of that weekly with
            |delta| nearest SHORT_DELTA (0.10) (Black-76 on the parity forward), 1 each.
    Stop  : the pair's combined premium ≥ COMBINED_SL_MULT (1.8) × its credit: a minute opening beyond it fills
            at that open (a gap is charged in full); within a minute the pair's peak is taken as one leg's high
            plus the other's low (the legs move against each other), filled at the level.
    Shift : after a stop, a fresh 0.10-delta pair on the SAME weekly one minute later, ≤ MAX_SHIFTS (2) a week,
            not on expiry day or after LAST_SHIFT_TIME (15:00). Each pair is its own trade.
    Exit  : EXIT_TIME (15:15) on the expiry session.

A week is skipped when no stored strike is within 0.05 of the target delta (the 2026 Dhan backfill and live
lakes keep only strikes near ATM). Validation: entries match the source's (62 of 83) but its 0.10-delta legs
carry more premium than ours (e.g. 2025-10-08: ~₹85 credit vs our ₹27), so its delta convention differs.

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
from greeks import b76_delta, years_to        # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'weekly_deep_otm_01delta_strangle_combined_sl_shift_out'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:30')
    min_entry_dte: int = int(os.environ.get('MIN_ENTRY_DTE', 3))
    short_delta: float = float(os.environ.get('SHORT_DELTA', 0.1))
    combined_sl_mult: float = float(os.environ.get('COMBINED_SL_MULT', 1.8))
    max_shifts: int = int(os.environ.get('MAX_SHIFTS', 2))
    last_shift_time: str = os.environ.get('LAST_SHIFT_TIME', '15:00')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def pick(day, ts, target):
    F = day.fwd(ts)
    if F is None:
        return None
    T = years_to(ts, day.expiry)
    t = ts - pd.Timedelta(minutes=1)
    if t not in day.close.index:
        return None
    row = day.close.loc[t]
    out = {}
    for typ in ('CE', 'PE'):
        c = [(int(s[len(day.p):-2]), p) for s, p in row.items() if s.endswith(typ) and p == p and p > 0]
        c = [(k, abs(b76_delta(F, k, T, p, typ))) for k, p in c if (k > F if typ == 'CE' else k < F)]
        c = [x for x in c if np.isfinite(x[1])]
        if not c:
            return None
        best = min(c, key=lambda x: abs(x[1] - target))
        if abs(best[1] - target) > 0.05:                    # the stored strike band does not reach that delta
            return None
        out[typ] = best[0]
    return out


def run_period(cfg, start, end):
    days = io.sessions(start, end + datetime.timedelta(days=10))
    trades, done = [], set()
    for d in [x for x in days if x <= end]:
        labs = io.lx().get(d) or []
        lab = labs[0] if labs else None
        if lab is None or lab in done or (io.last_session(lab) - d).days < cfg.min_entry_dte:
            continue
        done.add(lab)
        xd = io.last_session(lab)
        hold = [x for x in days if d <= x <= xd]
        t, shifts = pd.Timestamp(f'{d} {cfg.entry_time}'), 0
        qty = fc.lot(d, cfg.lot_mode)
        while True:
            day = io.Day(t.date(), label=lab)
            k = pick(day, t, cfg.short_delta) if day.ok else None
            if k is None:
                break
            s = {c: day.sym(k[c], c) for c in k}
            e = {c: day.at(s[c], t) for c in s}
            if None in e.values():
                break
            C = sum(e.values())
            out = None
            for x in [y for y in hold if y >= t.date()]:
                dy = day if x == t.date() else io.Day(x, label=lab)
                if not dy.ok:
                    continue
                lo = t if x == t.date() else pd.Timestamp(f'{x} 09:15')
                hi = pd.Timestamp(f'{x} {cfg.exit_time}') if x == xd else pd.Timestamp(f'{x} 15:30')
                idx = pd.date_range(lo, hi - pd.Timedelta(minutes=1), freq='1min')
                cols = {c: dy.bars(s[c]).reindex(idx).ffill() for c in s}
                for i, ts in enumerate(idx):
                    vo = sum(cols[c].Open.iloc[i] for c in s)
                    vc = sum(cols[c].Close.iloc[i] for c in s)
                    if np.isfinite(vo) and vo >= cfg.combined_sl_mult * C:
                        out = (ts, vo, 'combined SL'); break
                    # within the minute the legs move against each other: the pair's peak ≈ one leg's high + the other's low
                    vh = max(cols['CE'].High.iloc[i] + cols['PE'].Low.iloc[i], cols['CE'].Low.iloc[i] + cols['PE'].High.iloc[i])
                    if np.isfinite(vh) and vh >= cfg.combined_sl_mult * C:
                        out = (ts, cfg.combined_sl_mult * C, 'combined SL'); break
                if out:
                    break
                if x == xd:
                    xv = [io.price_at_or_before(dy.bars(s[c]), hi) for c in s]
                    if None in xv:                        # the strike left the stored band: no honest exit price
                        break
                    out = (hi, sum(xv), 'expiry')
            if out is None:
                break
            xt, X, why = out
            gross = (C - X) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=C * qty, buy=X * qty, orders=4, qty=qty)
            trades.append(dict(date=t.date(), entry_time=t, exit_time=xt, side='short', exit_reason=why, expiry=xd, ce_strike=k['CE'],
                               pe_strike=k['PE'], qty=qty, orders=4, entry_px=round(C, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2),
                               slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
            t = xt + pd.Timedelta(minutes=1)
            if why != 'combined SL' or shifts >= cfg.max_shifts or t.date() == xd or t.time() > datetime.time.fromisoformat(cfg.last_shift_time):
                break
            shifts += 1
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
