"""Survivor ladder: in the last 3 sessions before the weekly expiry, sell an OTM option against each 15-point step beyond yesterday's
range — NIFTY weekly options, positional to the expiry.

Rules (defaults in strategy.json): only the ACTIVE_SESSIONS (3) sessions before the nearest weekly's last session.
U / L = yesterday's NIFTY_F1 high / low; each session resets the triggers to its own U / L. Each minute START_TIME..LAST_SELL_TIME
(09:20..15:00) on NIFTY_F1: high ≥ the up-trigger → sell LOTS_PER_STEP (1) of the weekly put nearest forward − OFFSET_PTS (300) (−
NEAR_OFFSET_PTS 200 within NEAR_DTE (2) calendar days of expiry) at the next minute's open, and raise the up-trigger by STEP_PTS (15); low ≤
the down-trigger → the call at forward + 300, trigger − 15. ≤ MAX_LEGS_PER_SIDE (6) a side a week, ≤ MAX_NEW_LEGS_PER_DAY (6) a day. Reset:
the market more than RESET_GAP_PTS (90) below the up-trigger pulls it down to market + 90 (never below U); the down-trigger mirrors. Each
leg: bought back at LOSS_SAME_DAY_PCT (50) % above its sale price on its sale day, LOSS_LATER_PCT (30) % on later days (the level or the
worse open), or when it is in the money (NIFTY_F1 less the future-to-forward basis at its sale) and at a loss (next minute's open); target:
price < TARGET_PREMIUM (20) with a gain ≥ TARGET_GAIN_PCT (50) %. Whatever is left closes at EXIT_TIME (15:15) on the expiry day. One row per
weekly cycle (all its legs).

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
    name: str = 'nifty_survivor_ladder_otm_selling'
    active_sessions: int = int(os.environ.get('ACTIVE_SESSIONS', 3))
    offset_pts: int = int(os.environ.get('OFFSET_PTS', 300))
    near_offset_pts: int = int(os.environ.get('NEAR_OFFSET_PTS', 200))
    near_dte: int = int(os.environ.get('NEAR_DTE', 2))
    step_pts: float = float(os.environ.get('STEP_PTS', 15))
    reset_gap_pts: float = float(os.environ.get('RESET_GAP_PTS', 90))
    lots_per_step: int = int(os.environ.get('LOTS_PER_STEP', 1))
    max_legs_per_side: int = int(os.environ.get('MAX_LEGS_PER_SIDE', 6))
    max_new_legs_per_day: int = int(os.environ.get('MAX_NEW_LEGS_PER_DAY', 6))
    loss_same_day_pct: float = float(os.environ.get('LOSS_SAME_DAY_PCT', 50))
    loss_later_pct: float = float(os.environ.get('LOSS_LATER_PCT', 30))
    target_premium: float = float(os.environ.get('TARGET_PREMIUM', 20))
    target_gain_pct: float = float(os.environ.get('TARGET_GAIN_PCT', 50))
    start_time: str = os.environ.get('START_TIME', '09:20')
    last_sell_time: str = os.environ.get('LAST_SELL_TIME', '15:00')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    dd = ta.daily(f1)
    dd.index = dd.index.date
    sess = io.sessions(start - datetime.timedelta(days=10), end + datetime.timedelta(days=10))
    expiries = sorted({io.last_session(l) or l for v in io.lx().values() for l in v})
    trades = []
    for X in [e for e in expiries if start <= e <= end and e in sess]:
        k = sess.index(X)
        active = sess[max(0, k - cfg.active_sessions):k]
        if len(active) < cfg.active_sessions:
            continue
        lab = next((l for l in io.lx().get(active[0], []) if (io.last_session(l) or l) == X), None)
        if lab is None:
            continue
        legs, n_side = [], {'PE': 0, 'CE': 0}
        sells = buys = 0.0
        for x in active + [X]:
            day = io.Day(x, label=lab)
            if not day.ok:
                continue
            g = f1[f1.index.date == x]
            prev = dd[dd.index < x]
            if prev.empty or g.empty:
                continue
            U, L = prev.High.iloc[-1], prev.Low.iloc[-1]
            up, dn = U, L
            new_today = 0
            hi_ = day.ch.pivot_table(index=day.ch.index, columns='symbol', values='High')
            fs = day.fwd_series()
            t_close = pd.Timestamp(f'{X} {cfg.exit_time}') if x == X else pd.Timestamp(f'{x} 15:30')
            for t, h, l, c in zip(g.index, g.High.values, g.Low.values, g.Close.values):
                if t >= t_close:
                    break
                t1 = t + pd.Timedelta(minutes=1)
                for L_ in [z for z in legs if z['open']]:
                    s = L_['sym']
                    o = day.open.at[t, s] if (s in day.open and t in day.open.index) else np.nan
                    hh = hi_.at[t, s] if (s in hi_ and t in hi_.index) else np.nan
                    cl = day.close.at[t, s] if (s in day.close and t in day.close.index) else np.nan
                    lim = L_['e'] * (1 + (cfg.loss_same_day_pct if L_['day'] == x else cfg.loss_later_pct) / 100)
                    if np.isfinite(hh) and hh >= lim:
                        px = max(lim, o) if np.isfinite(o) else lim
                        L_.update(open=False, x=px, xt=t, why='leg stop'); buys += px; continue
                    if np.isfinite(cl) and cl < cfg.target_premium and cl <= L_['e'] * (1 - cfg.target_gain_pct / 100):
                        px = day.at(s, t1) or cl
                        L_.update(open=False, x=px, xt=t1, why='leg target'); buys += px; continue
                    adj = c - L_['basis']
                    itm = (adj < L_['k']) if L_['typ'] == 'PE' else (adj > L_['k'])
                    if itm and np.isfinite(cl) and cl > L_['e']:
                        px = day.at(s, t1) or cl
                        L_.update(open=False, x=px, xt=t1, why='leg stop'); buys += px
                if x == X or t < pd.Timestamp(f'{x} {cfg.start_time}') or t > pd.Timestamp(f'{x} {cfg.last_sell_time}'):
                    continue
                if up - c > cfg.reset_gap_pts:
                    up = max(U, c + cfg.reset_gap_pts)
                if c - dn > cfg.reset_gap_pts:
                    dn = min(L, c - cfg.reset_gap_pts)
                for typ, hit in (('PE', h >= up), ('CE', l <= dn)):
                    if not hit or n_side[typ] >= cfg.max_legs_per_side or new_today >= cfg.max_new_legs_per_day:
                        continue
                    F = fs.get(t, np.nan)
                    if not np.isfinite(F):
                        continue
                    off = cfg.near_offset_pts if (X - x).days <= cfg.near_dte else cfg.offset_pts
                    kk = min(day.strikes, key=lambda z: abs(z - (F - off if typ == 'PE' else F + off)))
                    s = day.sym(kk, typ)
                    e = day.at(s, t1)
                    if not e:
                        continue
                    for _ in range(cfg.lots_per_step):
                        legs.append(dict(sym=s, typ=typ, k=kk, e=e, et=t1, day=x, basis=c - F, open=True))
                        sells += e
                    n_side[typ] += 1; new_today += 1
                    if typ == 'PE':
                        up += cfg.step_pts
                    else:
                        dn -= cfg.step_pts
        if not legs:
            continue
        dX = io.Day(X, label=lab)
        t_end = pd.Timestamp(f'{X} {cfg.exit_time}')
        for L_ in [z for z in legs if z['open']]:
            px = io.price_at_or_before(dX.bars(L_['sym']), t_end) if dX.ok else None
            px = px if px is not None else 0.05
            L_.update(open=False, x=px, xt=t_end, why='expiry'); buys += px
        qty = fc.lot(active[0], cfg.lot_mode)
        gross = sum(z['e'] - z['x'] for z in legs) * qty
        brk, tax, slip = trade_costs(CHARGES, active[0], sell=sells * qty, buy=buys * qty, orders=2 * len(legs), qty=qty)
        reasons = [z['why'] for z in legs]
        why = 'expiry' if 'expiry' in reasons else max(set(reasons), key=reasons.count)
        trades.append(dict(date=legs[0]['et'].date(), entry_time=legs[0]['et'], exit_time=max(z['xt'] for z in legs), side='short',
                           exit_reason=why, legs=len(legs), expiry=X, qty=qty, orders=2 * len(legs), entry_px=round(sells, 2),
                           exit_px=round(buys, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=140_000 * max(1, max(n_side.values()))))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
