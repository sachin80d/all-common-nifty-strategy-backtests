"""Expiry-day OI pin fade — NIFTY weekly expiry day, ATM option buy toward the pin.

Rules (defaults in strategy.json):
    Entry : on the weekly's expiry day at CHECK_TIME_1 (11:00), again at CHECK_TIME_2 (13:00) if nothing traded; no entry after
            LAST_ENTRY (14:00). Pin (PIN_METHOD mid_max_oi) = the midpoint of the strikes holding the most call OI and the most put
            OI of the expiring weekly, OI as of OI_DELAY_SECS (120 s) before. Spot (NIFTY) > PIN_BAND_PTS (30) above it → buy the
            ATM put; > 30 below → the ATM call. One trade a day.
    Exits : the option down STOP_PCT (30) % (at the level or the worse open); spot reaching the pin (the option sold at the next
            minute's open); EXIT_TIME 15:15.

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
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'expiry_day_oi_pin_fade_buy'
    check_time_1: str = os.environ.get('CHECK_TIME_1', '11:00')
    check_time_2: str = os.environ.get('CHECK_TIME_2', '13:00')
    last_entry: str = os.environ.get('LAST_ENTRY', '14:00')
    pin_band_pts: float = float(os.environ.get('PIN_BAND_PTS', 30))
    pin_method: str = os.environ.get('PIN_METHOD', 'mid_max_oi')
    stop_pct: float = float(os.environ.get('STOP_PCT', 30))
    oi_delay_secs: int = int(os.environ.get('OI_DELAY_SECS', 120))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def pin(day, t, method):
    o = day.ch[day.ch.index < t]
    if o.empty:
        return None
    o = o[o.index == o.index.max()]
    c = {int(s[len(day.p):-2]): v for s, v in zip(o.symbol, o.OI) if s.endswith('CE')}
    p = {int(s[len(day.p):-2]): v for s, v in zip(o.symbol, o.OI) if s.endswith('PE')}
    if not c or not p:
        return None
    if method == 'mid_max_oi':
        return (max(c, key=c.get) + max(p, key=p.get)) / 2
    ks = np.array(sorted(set(c) | set(p)), float)
    cv, pv = np.array([c.get(int(k), 0) for k in ks]), np.array([p.get(int(k), 0) for k in ks])
    return float(ks[int(np.argmin([(cv * np.maximum(s - ks, 0) + pv * np.maximum(ks - s, 0)).sum() for s in ks]))])


def run_period(cfg, start, end):
    spot = fc.load('NIFTY')
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok or day.dte != 0 or 'OI' not in day.ch:
            continue
        sp = spot[spot.index.date == d].Close
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        for tc in (cfg.check_time_1, cfg.check_time_2):
            ts = pd.Timestamp(f'{d} {tc}')
            if ts > pd.Timestamp(f'{d} {cfg.last_entry}'):
                break
            P = pin(day, ts - pd.Timedelta(seconds=cfg.oi_delay_secs), cfg.pin_method)
            s0 = sp[sp.index < ts]
            if P is None or s0.empty:
                continue
            S = float(s0.iloc[-1])
            if abs(S - P) <= cfg.pin_band_pts:
                continue
            typ, side = ('PE', -1) if S > P else ('CE', 1)
            k = day.atm(ts)
            s = day.sym(k, typ) if k else None
            e = day.at(s, ts) if s else None
            if e is None:
                continue
            b = day.bars(s)
            st = io.long_leg_exit(b, e, ts, t_end, e * (1 - cfg.stop_pct / 100))
            w = sp[(sp.index >= ts) & (sp.index < t_end)]
            hit = w[(w >= P) if side > 0 else (w <= P)]
            tg = hit.index[0] + pd.Timedelta(minutes=1) if len(hit) else None
            if st and (tg is None or st[1] < tg):
                xp, xt, why = st[0], st[1], 'premium stop'
            elif tg is not None and tg < t_end:
                xp, xt, why = io.price_at_or_before(b, tg), tg, 'reached pin'
            else:
                xp, xt, why = io.price_at_or_before(b, t_end), t_end, 'time'
            qty = fc.lot(d, cfg.lot_mode)
            gross = (xp - e) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
            trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='long', exit_reason=why, symbol=s, pin=P, qty=qty, orders=2,
                               entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                               net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
            break
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
