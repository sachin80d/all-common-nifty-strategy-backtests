"""Long ATM straddle, gamma-sized, delta-hedged with futures every minute — NIFTY weekly options + near-month futures, positional.

Rules (defaults in strategy.json; SIZE_MODE gamma):
    Entry : when flat at ENTRY_TIME (09:30) — or the minute after an exit, same session — buy the ATM call and put (strike nearest the
            parity forward) of the nearest weekly with ≥ MIN_DTE (5) calendar days. Lots = round(1 / (straddle gamma × MOVE_PTS 90)) so a
            90-point move shifts its delta by about one futures lot (Black-76 gamma from the legs' own IVs), 1..MAX_LOTS (10).
    Hedge : every CHECK_MIN (1) minute, net delta = lots × lot × (Δcall + Δput) (Black-76 on the bar just closed) + futures held; when
            it is more than DELTA_BAND_LOTS (1) lots from zero, whole NIFTY_F1 lots are traded at the next minute's open to bring it back
            toward zero.
    Exits : the position (options + futures) has lost DAILY_LOSS_PCT (20) % of the debit within one session ('daily loss limit'); the
            straddle's IV (mean of its legs) is IV_SPIKE_PCT (20) % above entry ('IV spike'); from the THETA_DAYS (3)-rd session held, at
            THETA_TIME (15:00), the futures scalps of the last 3 sessions made less than the straddle's Black-76 theta over the same
            calendar days ('theta beats scalps'); else EXIT_TIME (15:15) EXIT_SESSIONS_BEFORE (1) session before the expiry session.
            Everything — both legs and the futures — closes at the next minute's open.
A trade row is one straddle cycle: options and futures P&L together, costs from both (futures orders at futures rates).

    python backtest.py 2021-10-01 2026-09-30
"""
import datetime
import math
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import intra_options as io                    # noqa: E402
from greeks import b76_iv, years_to           # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'long_straddle_gamma_scalp_futures_75_delta_band'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:30')
    min_dte: int = int(os.environ.get('MIN_DTE', 5))
    size_mode: str = os.environ.get('SIZE_MODE', 'gamma')
    move_pts: float = float(os.environ.get('MOVE_PTS', 90))
    max_lots: int = int(os.environ.get('MAX_LOTS', 10))
    lots: int = int(os.environ.get('LOTS', 4))
    delta_band_lots: float = float(os.environ.get('DELTA_BAND_LOTS', 1.0))
    check_min: int = int(os.environ.get('CHECK_MIN', 1))
    daily_loss_pct: float = float(os.environ.get('DAILY_LOSS_PCT', 20))
    iv_spike_pct: float = float(os.environ.get('IV_SPIKE_PCT', 20))
    theta_days: int = int(os.environ.get('THETA_DAYS', 3))
    theta_time: str = os.environ.get('THETA_TIME', '15:00')
    exit_sessions_before: int = int(os.environ.get('EXIT_SESSIONS_BEFORE', 1))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def greeks(F, K, T, px, typ):
    """(iv, delta, gamma, theta per calendar day) from the option's price."""
    v = b76_iv(F, K, T, px, typ)
    if not np.isfinite(v):
        return np.nan, np.nan, np.nan, np.nan
    sd = v * math.sqrt(T)
    d1 = (math.log(F / K) + sd * sd / 2) / sd
    dl = norm.cdf(d1) if typ == 'CE' else norm.cdf(d1) - 1
    g = norm.pdf(d1) / (F * sd)
    th = -F * norm.pdf(d1) * v / (2 * math.sqrt(T)) / 365
    return v, dl, g, th


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    sess = io.sessions(start - datetime.timedelta(days=5), end + datetime.timedelta(days=20))
    trades = []
    t_next = pd.Timestamp(f'{start} {cfg.entry_time}')
    while t_next.date() <= end:
        d = t_next.date()
        if d not in sess:
            nx = next((x for x in sess if x > d), None)
            if nx is None:
                break
            t_next = pd.Timestamp(f'{nx} {cfg.entry_time}'); continue
        lab = next((l for l in io.labels_from(d) if ((io.last_session(l) or l) - d).days >= cfg.min_dte), None)
        day = io.Day(d, label=lab) if lab else None
        nxt_day = pd.Timestamp(f'{sess[sess.index(d) + 1]} {cfg.entry_time}') if sess.index(d) + 1 < len(sess) else None
        if day is None or not day.ok:
            if nxt_day is None:
                break
            t_next = nxt_day; continue
        ts = t_next
        F, K = day.fwd(ts), day.atm(ts)
        if F is None or K is None:
            t_next = nxt_day; continue
        sc, sp = day.sym(K, 'CE'), day.sym(K, 'PE')
        ec, ep = day.at(sc, ts), day.at(sp, ts)
        if not ec or not ep:
            t_next = nxt_day; continue
        T = years_to(ts, day.expiry)
        gc, gp = greeks(F, K, T, ec, 'CE'), greeks(F, K, T, ep, 'PE')
        if not (np.isfinite(gc[2]) and np.isfinite(gp[2])):
            t_next = nxt_day; continue
        lots = cfg.lots if cfg.size_mode == 'fixed' else int(np.clip(round(1 / ((gc[2] + gp[2]) * cfg.move_pts)), 1, cfg.max_lots))
        iv0 = (gc[0] + gp[0]) / 2
        ls = fc.lot(d, cfg.lot_mode)
        q = lots * ls
        debit = (ec + ep) * q
        k_exp = sess.index(day.expiry) if day.expiry in sess else None
        if k_exp is None:
            t_next = nxt_day; continue
        last_day = sess[k_exp - cfg.exit_sessions_before]
        t_last = pd.Timestamp(f'{last_day} {cfg.exit_time}')
        fut, fut_cash, fut_turn, fut_orders = 0, 0.0, 0.0, 0         # futures shares held, cash from futures trades
        scalp_by_day = {}
        out = None
        held = [x for x in sess if d <= x <= last_day]
        for x in held:
            dd = day if x == d else io.Day(x, label=lab)
            if not dd.ok:
                continue
            g = f1[f1.index.date == x]
            cl = dd.close.reindex(columns=[sc, sp]).ffill()
            fs = dd.fwd_series()
            lo = ts if x == d else pd.Timestamp(f'{x} 09:15')
            hi = t_last if x == last_day else pd.Timestamp(f'{x} 15:29')
            mins = cl.index[(cl.index >= lo) & (cl.index < hi - pd.Timedelta(minutes=1))]
            sess_start_val = None
            fut_cash_day0 = fut_cash
            for tb in mins:
                tt = tb + pd.Timedelta(minutes=1)
                c, p = cl.at[tb, sc], cl.at[tb, sp]
                Fm = fs.get(tb, np.nan)
                fpx = g.Close.get(tb, np.nan)
                if not (np.isfinite(c) and np.isfinite(p) and np.isfinite(Fm) and np.isfinite(fpx)):
                    continue
                val = (c + p) * q + fut_cash + fut * fpx                 # options + futures marked
                if sess_start_val is None:
                    sess_start_val = val if x != d else debit
                Tm = years_to(tt, day.expiry)
                a, bq = greeks(Fm, K, Tm, c, 'CE'), greeks(Fm, K, Tm, p, 'PE')
                if val - sess_start_val <= -cfg.daily_loss_pct / 100 * debit:
                    out = (tt, 'daily loss limit'); break
                if np.isfinite(a[0]) and np.isfinite(bq[0]) and (a[0] + bq[0]) / 2 >= iv0 * (1 + cfg.iv_spike_pct / 100):
                    out = (tt, 'IV spike'); break
                if x != d and len([y for y in held if y <= x]) >= cfg.theta_days and tt == pd.Timestamp(f'{x} {cfg.theta_time}'):
                    last3 = [y for y in held if y <= x][-cfg.theta_days:]
                    scalps = sum(scalp_by_day.get(y, 0.0) for y in last3[:-1]) + (fut_cash - fut_cash_day0 + fut * fpx)
                    days_cal = (x - last3[0]).days + 1
                    theta = -(a[3] + bq[3]) * q * days_cal if np.isfinite(a[3]) and np.isfinite(bq[3]) else 0.0
                    if scalps < theta:
                        out = (tt, 'theta beats scalps'); break
                if (tt.minute % cfg.check_min) == 0 and np.isfinite(a[1]) and np.isfinite(bq[1]):
                    net = q * (a[1] + bq[1]) + fut
                    if abs(net) > cfg.delta_band_lots * ls:
                        k = int(round(net / ls))
                        px = g.Open.get(tt, np.nan)
                        if k and np.isfinite(px):
                            fut -= k * ls
                            fut_cash += k * ls * px
                            fut_turn += abs(k) * ls * px
                            fut_orders += 1
            if out:
                break
            ge = g[g.index <= pd.Timestamp(f'{x} 15:29')]
            if len(ge):
                scalp_by_day[x] = fut_cash - fut_cash_day0 + fut * float(ge.Close.iloc[-1]) - (0 if x == d else 0)
        if out is None:
            out = (t_last, f'{cfg.exit_sessions_before} session(s) before expiry')
        xt = out[0]
        xd = io.Day(xt.date(), label=lab) if xt.date() != d else day
        xc = xd.at(sc, xt) if xt < t_last else None
        xp = xd.at(sp, xt) if xt < t_last else None
        xc = xc if xc is not None else io.price_at_or_before(xd.bars(sc), xt)
        xp = xp if xp is not None else io.price_at_or_before(xd.bars(sp), xt)
        fx, _ = fc.price_at(f1[f1.index.date == xt.date()], xt)
        if xc is None or xp is None or fx is None:
            print(f'  skipped {d}: {sc}/{sp} not priced at the exit {xt} (outside the stored strike band)')
            t_next = nxt_day; continue
        if fut:
            fut_cash += fut * fx; fut_turn += abs(fut) * fx; fut_orders += 1; fut = 0
        gross = (xc + xp - ec - ep) * q + fut_cash
        b1, t1, s1 = trade_costs(CHARGES, d, sell=(xc + xp) * q, buy=(ec + ep) * q, orders=4, qty=q)
        b2, t2, s2 = trade_costs(CHARGES, d, sell=fut_turn / 2, buy=fut_turn / 2, orders=fut_orders, qty=ls, kind='future') if fut_orders else (0, 0, 0)
        brk, tax, slip = b1 + b2, t1 + t2, s1 + s2
        trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='long', exit_reason=out[1], strike=K, expiry=day.expiry, lots=lots, qty=q,
                           orders=4 + fut_orders, hedges=fut_orders, entry_px=round(ec + ep, 2), exit_px=round(xc + xp, 2),
                           futures_pnl=round(fut_cash, 2), gross_pnl=round(gross, 2), slippage=round(slip, 2), brokerage=round(brk, 2),
                           taxes=round(tax, 2), net_pnl=round(gross - slip - brk - tax, 2), margin=round(debit + 150_000)))
        t_next = xt + pd.Timedelta(minutes=1)
        if t_next >= pd.Timestamp(f'{xt.date()} 15:00'):
            k = sess.index(xt.date())
            if k + 1 >= len(sess):
                break
            t_next = pd.Timestamp(f'{sess[k + 1]} {cfg.entry_time}')
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
