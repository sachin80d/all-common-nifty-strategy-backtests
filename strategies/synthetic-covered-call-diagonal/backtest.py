"""Poor man's covered call: a deep-ITM (0.8-delta) monthly call ~60 days out, financed by selling a 0.25-delta weekly call every week —
NIFTY options, positional.

Rules (defaults in strategy.json): when flat, at ENTRY_TIME (09:20) buy 1 lot of the call nearest LONG_DELTA (0.8) of
the monthly expiry nearest LONG_DTE (60) calendar days out within LONG_MIN_DTE..LONG_MAX_DTE (45..75) (far_month.strike_for_delta / quote:
the options lake, else the Dhan far-month lake / Black-76 estimate). Against it, sell 1 lot of the nearest weekly call nearest SHORT_DELTA
(0.25) |delta| (Black-76 on that weekly's forward, closes of the bar ending then; strike above the long call's, expiring before it); on each
weekly expiry day at SHORT_ROLL_TIME (15:15) it is bought back and the next weekly's 0.25 call sold; a short that cannot be sold is retried at
09:20 each session. Stop: the long call (minute closes) worth LONG_STOP_PCT (30) % less than its cost → everything closes at the next minute.
Roll: at 09:20 on the first session the long call has < ROLL_DTE (30) days left, everything closes and a new long ~60 days out is bought one
minute later. One trade row per long-call cycle (its shorts included).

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
import intra_options as io                    # noqa: E402
import pos_options as po                      # noqa: E402
from greeks import b76_delta, years_to        # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'poor_mans_covered_call_nifty_deep_itm_leap_weekly_short'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    long_delta: float = float(os.environ.get('LONG_DELTA', 0.8))
    long_dte: int = int(os.environ.get('LONG_DTE', 60))
    long_min_dte: int = int(os.environ.get('LONG_MIN_DTE', 45))
    long_max_dte: int = int(os.environ.get('LONG_MAX_DTE', 75))
    roll_dte: int = int(os.environ.get('ROLL_DTE', 30))
    short_delta: float = float(os.environ.get('SHORT_DELTA', 0.25))
    short_roll_time: str = os.environ.get('SHORT_ROLL_TIME', '15:15')
    long_stop_pct: float = float(os.environ.get('LONG_STOP_PCT', 30))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def short_call(d, t, above, before):
    """(label, symbol, price) of the nearest weekly 0.25-delta call above `above` expiring before `before`, or None."""
    lab = next((l for l in io.labels_from(d) if (io.last_session(l) or l) < before and (io.last_session(l) or l) >= d), None)
    if lab is None:
        return None
    day = io.Day(d, label=lab)
    if not day.ok:
        return None
    if day.expiry == d and t >= pd.Timestamp(f'{d} 15:00'):
        labs = [l for l in io.labels_from(d) if (io.last_session(l) or l) > d and (io.last_session(l) or l) < before]
        if not labs:
            return None
        lab = labs[0]
        day = io.Day(d, label=lab)
        if not day.ok:
            return None
    F = day.fwd(t)
    tb = t - pd.Timedelta(minutes=1)
    if F is None or tb not in day.close.index:
        return None
    row = day.close.loc[tb]
    T = years_to(t, day.expiry)
    best = None
    for k in day.strikes:
        if k <= above:
            continue
        px = row.get(day.sym(k, 'CE'), np.nan)
        if np.isfinite(px):
            dl = b76_delta(F, k, T, px, 'CE')
            if np.isfinite(dl) and (best is None or abs(dl - SHORT_D) < best[0]):
                best = (abs(dl - SHORT_D), k)
    if best is None:
        return None
    s = day.sym(best[1], 'CE')
    e = day.at(s, t)
    return (lab, day.expiry, s, e) if e else None


SHORT_D = 0.25


def buy_back(label, sym, t):
    """The short call's price at instant t: that minute's open, else the last print before it (this session, then earlier ones)."""
    x = t.date()
    for _ in range(5):
        dd = io.Day(x, label=label)
        if dd.ok:
            p = dd.at(sym, t) if x == t.date() else None
            p = p if p is not None else io.price_at_or_before(dd.bars(sym), t if x == t.date() else pd.Timestamp(f'{x} 15:30'))
            if p is not None:
                return p
        prev = [y for y in io.sessions(x - datetime.timedelta(days=7), x) if y < x]
        if not prev:
            break
        x = prev[-1]
    return None


def run_period(cfg, start, end):
    global SHORT_D
    SHORT_D = cfg.short_delta
    days = fm.trading_days(start - datetime.timedelta(days=5), end + datetime.timedelta(days=90))
    fm.setup(days)
    mexp = fm.monthly_expiries(days)
    trades = []
    t = pd.Timestamp(f'{next(x for x in days if x >= start)} {cfg.entry_time}')
    while t.date() <= end:
        d = t.date()
        E = min((e for e in mexp if cfg.long_min_dte <= (e - d).days <= cfg.long_max_dte), key=lambda e: abs((e - d).days - cfg.long_dte), default=None)
        if E is None:
            d = days[days.index(d) + 1]; t = pd.Timestamp(f'{d} {cfg.entry_time}'); continue
        K, _, _ = fm.strike_for_delta(d, E, t, cfg.long_delta, 'CE')
        le = fm.quote(d, E, K, 'CE', t)[0] if K else None
        if le is None:
            d = days[days.index(d) + 1]; t = pd.Timestamp(f'{d} {cfg.entry_time}'); continue
        ls_ = f'{po.prefix(E)}{K}CE'
        fm.CTX[ls_] = E
        roll_day = next(x for x in days if x > d and (E - x).days < cfg.roll_dte)
        t_roll = pd.Timestamp(f'{roll_day} {cfg.entry_time}')
        short, realized, sells, buys, orders = None, 0.0, 0.0, le, 1
        out = None
        for x in [y for y in days if d <= y <= roll_day]:
            if short is None and (x > d or t <= pd.Timestamp(f'{x} {cfg.entry_time}')):
                tt = max(t, pd.Timestamp(f'{x} {cfg.entry_time}'))
                short = short_call(x, tt, K, E)
                if short:
                    sells += short[3]; orders += 1
            lb = fm.load_symbols(x, [ls_])[ls_]
            lo = t if x == d else pd.Timestamp(f'{x} 09:15')
            hi = t_roll if x == roll_day else pd.Timestamp(f'{x} 15:30')
            lb = lb[(lb.index >= lo) & (lb.index < hi)]
            hit = lb[lb.Close <= le * (1 - cfg.long_stop_pct / 100)]
            t_roll_short = pd.Timestamp(f'{short[1]} {cfg.short_roll_time}') if short and short[1] == x else None
            if len(hit) and (t_roll_short is None or hit.index[0] < t_roll_short):
                out = (hit.index[0] + pd.Timedelta(minutes=1), 'long call -30%'); break
            if t_roll_short is not None:
                bx = buy_back(short[0], short[2], t_roll_short)
                if bx is not None:
                    realized += short[3] - bx; buys += bx; orders += 1
                short = short_call(x, t_roll_short, K, E)
                if short:
                    sells += short[3]; orders += 1
        out = out or (t_roll, 'roll long call (<30 DTE)')
        xt = out[0]
        lx_ = fm.quote(xt.date(), E, K, 'CE', xt)[0]
        if lx_ is None:
            print(f'  skipped {d}: long call not priced at {xt}')
            t = pd.Timestamp(f'{days[days.index(xt.date()) + 1]} {cfg.entry_time}'); continue
        if short:
            bx = buy_back(short[0], short[2], xt)
            if bx is None:
                print(f'  {d}: short {short[2]} not priced at {xt}; skipped cycle')
                t = pd.Timestamp(f'{days[days.index(xt.date()) + 1]} {cfg.entry_time}'); continue
            realized += short[3] - bx; buys += bx; orders += 1
        sells += lx_; orders += 1
        qty = fc.lot(d, cfg.lot_mode)
        gross = (lx_ - le + realized) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sells * qty, buy=buys * qty, orders=orders, qty=qty)
        trades.append(dict(date=d, entry_time=t, exit_time=xt, side='long', exit_reason=out[1], long_call=ls_, qty=qty, orders=orders,
                           entry_px=round(le, 2), exit_px=round(lx_, 2), shorts_pnl=round(realized * qty, 2), gross_pnl=round(gross, 2),
                           slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(le * qty + 50_000)))
        print(f'    {d} {ls_} {le:.1f} → {xt} {lx_:.1f} {out[1]} shorts ₹{realized * qty:,.0f} gross ₹{gross:,.0f}', flush=True)
        t = xt + pd.Timedelta(minutes=1) if out[1].startswith('roll') else pd.Timestamp(f'{days[days.index(xt.date()) + 1]} {cfg.entry_time}')
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period, note='long monthly calls partly model-priced (far-month lake / Black-76)')
