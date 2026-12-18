"""Max-pain-centred weekly iron condor with side stops — NIFTY.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (10:00) on the session DAYS_BEFORE_EXPIRY (3) sessions before the nearest weekly's last session. Centre =
            that weekly's max pain from OI as of the entry. Sell the call nearest C + DIST_PTS (200) and the put nearest C − 200;
            WINGS: buy the call WING_PTS (200) above the short call and the put 200 below the short put. 1 each; one condor per
            weekly. No trade when a short strike is already in the money (spot beyond it).
    Stop  : SIDE STOP — when spot (NIFTY 1-min) crosses a short strike, that side's short and wing are bought back at the next
            minute's open; the other side stays. MAX_LOSS_X_CREDIT (0 = off).
    Exit  : EXIT_TIME (15:15) on the expiry day.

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
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'max_pain_centred_weekly_iron_condor'
    days_before_expiry: int = int(os.environ.get('DAYS_BEFORE_EXPIRY', 3))
    entry_time: str = os.environ.get('ENTRY_TIME', '10:00')
    dist_pts: float = float(os.environ.get('DIST_PTS', 200))
    wings: bool = os.environ.get('WINGS', '1') != '0'
    wing_pts: float = float(os.environ.get('WING_PTS', 200))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def max_pain(day, t):
    o = day.ch[day.ch.index < t]
    if o.empty:
        return None
    o = o[o.index == o.index.max()]
    ks = np.array(day.strikes, float)
    c = np.array([o[o.symbol == day.sym(k, 'CE')].OI.sum() for k in day.strikes])
    p = np.array([o[o.symbol == day.sym(k, 'PE')].OI.sum() for k in day.strikes])
    return float(ks[int(np.argmin([(c * np.maximum(s - ks, 0) + p * np.maximum(ks - s, 0)).sum() for s in ks]))])


def side_value(days, lab, legs, t0, xd, t_end, spot, short_k, side):
    """Exit prices of one side's legs: when spot crosses short_k (call side: above) at the next minute's open, else t_end."""
    for x in [y for y in days if t0.date() <= y <= xd]:
        sp = spot[spot.index.date == x].Close
        w = sp[(sp.index >= (t0 if x == t0.date() else pd.Timestamp(f'{x} 09:15'))) & (sp.index < (t_end if x == xd else pd.Timestamp(f'{x} 15:30')))]
        hit = w[(w > short_k) if side == 'CE' else (w < short_k)]
        if len(hit):
            t = hit.index[0] + pd.Timedelta(minutes=1)
            dy = io.Day(x, label=lab)
            return {n: io.price_at_or_before(dy.bars(s), t) for n, s in legs.items()}, t, f'leg spot crossed short {"call" if side == "CE" else "put"}'
    dy = io.Day(xd, label=lab)
    return {n: io.price_at_or_before(dy.bars(s), t_end) for n, s in legs.items()}, t_end, 'expiry day exit'


def run_period(cfg, start, end):
    spot = fc.load('NIFTY')
    days = io.sessions(start, end + datetime.timedelta(days=10))
    labels = sorted({l for d in days for l in io.lx()[d][:1]})
    trades = []
    for lab in labels:
        xd = io.last_session(lab)
        if xd not in days:
            continue
        i = days.index(xd) - cfg.days_before_expiry
        if i < 0 or not start <= days[i] <= end:
            continue
        d = days[i]
        ts, t_end = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{xd} {cfg.exit_time}')
        day = io.Day(d, label=lab)
        if not day.ok or 'OI' not in day.ch:
            continue
        C = max_pain(day, ts)
        s0 = spot[spot.index < ts]
        if C is None or s0.empty:
            continue
        S = float(s0.Close.iloc[-1])
        sc = min(day.strikes, key=lambda k: abs(k - (C + cfg.dist_pts)))
        sp = min(day.strikes, key=lambda k: abs(k - (C - cfg.dist_pts)))
        if S >= sc or S <= sp:
            continue
        sides = {'CE': {'S': day.sym(sc, 'CE')}, 'PE': {'S': day.sym(sp, 'PE')}}
        if cfg.wings:
            sides['CE']['W'] = day.sym(sc + cfg.wing_pts, 'CE')
            sides['PE']['W'] = day.sym(sp - cfg.wing_pts, 'PE')
        e = {(t, n): day.at(s, ts) for t, lg in sides.items() for n, s in lg.items()}
        if None in e.values():
            continue
        gross, sell, buy, reasons, xts = 0.0, 0.0, 0.0, [], []
        ok = True
        for t, lg in sides.items():
            x, xt, why = side_value(days, lab, lg, ts, xd, t_end, spot, sc if t == 'CE' else sp, t)
            if None in x.values():
                ok = False; break
            for n in lg:
                sg = -1 if n == 'S' else 1
                gross += -sg * (e[(t, n)] - x[n])
                sell += e[(t, n)] if sg < 0 else x[n]
                buy += x[n] if sg < 0 else e[(t, n)]
            reasons.append(why); xts.append(xt)
        if not ok:
            continue
        qty = fc.lot(d, cfg.lot_mode)
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell * qty, buy=buy * qty, orders=2 * len(e), qty=qty)
        why = next((r for r in reasons if r != 'expiry day exit'), 'expiry day exit')
        trades.append(dict(date=d, entry_time=ts, exit_time=max(xts), side='short', exit_reason=why, max_pain=C, short_call=sc, short_put=sp,
                           qty=qty, orders=2 * len(e), entry_px=0.0, exit_px=0.0, gross_pnl=round(gross * qty, 2), slippage=slip,
                           brokerage=brk, taxes=tax, net_pnl=round(gross * qty - slip - brk - tax, 2), margin=65_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
