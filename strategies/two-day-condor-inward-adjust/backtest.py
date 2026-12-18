"""Weekly iron condor at forward ± 375 with 150-point wings, 2 sessions before expiry; roll the untested side in — NIFTY weekly options.

Rules (defaults in strategy.json): at ENTRY_TIME (09:30) on the session ENTRY_DTE_TRADING_DAYS (2) sessions before
the nearest weekly's last session: reference = that expiry's parity forward; sell the call nearest reference + SHORT_OFFSET_PTS (375) and
the put nearest reference − 375, buy wings WING_PTS (150) beyond each; 1 lot each. Every minute on NIFTY spot (1-min bars):
    Stop  : spot trades through a short strike → everything closes (at that minute's open if it opened through, else the next minute's
            open).
    Adjust: spot has moved ADJUST_TRIGGER_PTS (150) toward one short since entry / the last adjustment → the other (untested) spread is
            bought back and re-sold 375 from the current price (that minute's close) with its 150 wing, only if that moves it closer;
            at the next minute's open. ≤ MAX_ADJUSTMENTS (2), none before NO_ADJUST_BEFORE (09:20) in a session.
    Exit  : EXIT_TIME (15:15) on the expiry day. Each spread's exit value is floored at its intrinsic value on that minute's parity
            forward (deep in-the-money legs print stale prices in the 2026 near-ATM backfill).

    python backtest.py 2021-10-01 2026-09-30
"""
import datetime
import os
import sys
from dataclasses import dataclass

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import intra_options as io                    # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'weekly_iron_condor_2dte_350pt_shorts_move_untested'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:30')
    entry_dte_trading_days: int = int(os.environ.get('ENTRY_DTE_TRADING_DAYS', 2))
    short_offset_pts: int = int(os.environ.get('SHORT_OFFSET_PTS', 375))
    wing_pts: int = int(os.environ.get('WING_PTS', 150))
    adjust_trigger_pts: int = int(os.environ.get('ADJUST_TRIGGER_PTS', 150))
    max_adjustments: int = int(os.environ.get('MAX_ADJUSTMENTS', 2))
    no_adjust_before: str = os.environ.get('NO_ADJUST_BEFORE', '09:20')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def nearest(strikes, x):
    return min(strikes, key=lambda k: abs(k - x))


def run_period(cfg, start, end):
    spot = fc.load('NIFTY')
    all_days = io.sessions(start - datetime.timedelta(days=10), end + datetime.timedelta(days=20))
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok:
            continue
        j = all_days.index(d)
        if j + cfg.entry_dte_trading_days >= len(all_days) or all_days[j + cfg.entry_dte_trading_days] != day.expiry:
            continue
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        F = day.fwd(ts)
        if F is None:
            continue
        kc = nearest(day.strikes, F + cfg.short_offset_pts)
        kp = nearest(day.strikes, F - cfg.short_offset_pts)
        sp = {'C': (kc, nearest(day.strikes, kc + cfg.wing_pts)), 'P': (kp, nearest(day.strikes, kp - cfg.wing_pts))}
        typ = {'C': 'CE', 'P': 'PE'}

        def px(dd, side, ts_):
            s, l = sp[side]
            a, b = dd.at(dd.sym(s, typ[side]), ts_), dd.at(dd.sym(l, typ[side]), ts_)
            return (a, b) if a is not None and b is not None else None

        ent = {sd: px(day, sd, ts) for sd in sp}
        if any(v is None for v in ent.values()):
            continue
        sells = sum(v[0] for v in ent.values())
        buys = sum(v[1] for v in ent.values())
        realized, adj, orders = 0.0, 0, 8
        credit0 = sells - buys
        ref = None
        out = None
        for x in [y for y in all_days if d <= y <= day.expiry]:
            dd = day if x == d else io.Day(x, label=day.label)
            if not dd.ok:
                continue
            sx = spot[spot.index.date == x]
            lo_t = ts if x == d else pd.Timestamp(f'{x} 09:15')
            hi_t = pd.Timestamp(f'{x} {cfg.exit_time}') if x == day.expiry else pd.Timestamp(f'{x} 15:30')
            sx = sx[(sx.index >= lo_t) & (sx.index < hi_t)]
            if ref is None and len(sx):
                ref = float(sx.Open.iloc[0])
            for t, o, h, l, c in zip(sx.index, sx.Open.values, sx.High.values, sx.Low.values, sx.Close.values):
                kc, kp = sp['C'][0], sp['P'][0]
                if o >= kc or o <= kp:
                    out = (t, 'tested short ITM'); break
                if h >= kc or l <= kp:
                    out = (min(t + pd.Timedelta(minutes=1), hi_t), 'tested short ITM'); break
                if adj < cfg.max_adjustments and t >= pd.Timestamp(f'{x} {cfg.no_adjust_before}') and t > ts:
                    mv = None
                    if h - ref >= cfg.adjust_trigger_pts:
                        mv = ('P', nearest(dd.strikes, c - cfg.short_offset_pts))
                        closer = mv[1] > sp['P'][0]
                    elif ref - l >= cfg.adjust_trigger_pts:
                        mv = ('C', nearest(dd.strikes, c + cfg.short_offset_pts))
                        closer = mv[1] < sp['C'][0]
                    if mv and closer:
                        t1 = t + pd.Timedelta(minutes=1)
                        side, kn = mv
                        old = px(dd, side, t1)
                        wing = nearest(dd.strikes, kn - cfg.wing_pts if side == 'P' else kn + cfg.wing_pts)
                        new = (dd.at(dd.sym(kn, typ[side]), t1), dd.at(dd.sym(wing, typ[side]), t1))
                        if old and None not in new:
                            realized += (ent[side][0] - old[0]) - (ent[side][1] - old[1])
                            buys += old[0]; sells += old[1]
                            sp[side], ent[side] = (kn, wing), new
                            sells += new[0]; buys += new[1]
                            adj += 1; orders += 4; ref = c
            if out:
                break
        if out is None:
            out = (pd.Timestamp(f'{day.expiry} {cfg.exit_time}'), 'expiry')
        xd = io.Day(out[0].date(), label=day.label) if out[0].date() != d else day
        xp = {}
        for side in sp:
            s, l = sp[side]
            bs, bl = xd.bars(xd.sym(s, typ[side])), xd.bars(xd.sym(l, typ[side]))
            a = xd.at(xd.sym(s, typ[side]), out[0]) if out[1] != 'expiry' else None
            b = xd.at(xd.sym(l, typ[side]), out[0]) if out[1] != 'expiry' else None
            xp[side] = (a if a is not None else io.price_at_or_before(bs, out[0]), b if b is not None else io.price_at_or_before(bl, out[0]))
        if any(None in v for v in xp.values()):
            continue
        Fx = xd.fwd(out[0])
        if Fx is not None:                               # a spread is never worth less than its intrinsic (stale deep-ITM prints)
            for side in sp:
                s, l = sp[side]
                intr = min(abs(s - l), max(0.0, (Fx - s) if side == 'C' else (s - Fx)))
                if xp[side][0] - xp[side][1] < intr:
                    xp[side] = (xp[side][1] + intr, xp[side][1])
        pnl = realized + sum((ent[sd][0] - xp[sd][0]) - (ent[sd][1] - xp[sd][1]) for sd in sp)
        buys += sum(v[0] for v in xp.values()); sells += sum(v[1] for v in xp.values())
        qty = fc.lot(d, cfg.lot_mode)
        gross = pnl * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sells * qty, buy=buys * qty, orders=orders, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=out[0], side='short', exit_reason=out[1], adjustments=adj, qty=qty, orders=orders,
                           entry_px=round(credit0, 2), exit_px=round(credit0 - pnl, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                           taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=65_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
