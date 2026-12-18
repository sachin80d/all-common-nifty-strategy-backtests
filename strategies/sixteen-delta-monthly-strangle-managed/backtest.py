"""Monthly 16-delta short strangle, 45 DTE in, managed to 21 DTE — NIFTY, positional.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (15:00) on the first session a monthly is ENTRY_DTE ± DTE_WINDOW (45 ± 3)
            calendar days away, when flat and India VIX's previous close < SKIP_VIX_ABOVE (35): sell
            the SHORT_DELTA (0.16) call and put of that monthly, 1 each.
    Adjust: every CHECK_EVERY (5 min) — when a short's |delta| reaches TESTED_DELTA (0.35), buy back
            the OTHER short and sell that side again at ROLL_TO_DELTA (0.30); at most MAX_ROLLS (1).
    Exits : P&L ≥ TP_PCT (50) % of the entry credit (target); loss ≥ LOSS_MULT (2) × the entry credit
            (stop); otherwise EXIT_TIME (15:00) on the last session with ≥ MANAGE_DTE (21) days left.

Data: the 45-DTE monthly is the next monthly (far_month.py): the options lake once it is the
current monthly, the Dhan far-month lake (ATM±3) before, and Black-76 estimates for minutes a strike
has no print — 16-delta strikes are ~1,000 points out, so most of their minutes are estimated
(est_pct per trade). Target / stop are tested every minute on the worst / best case of the bar
(shorts at highs for the stop) and fill at the level, or at the bar's open if that is already worse.

    python backtest.py 2021-10-01 2026-10-30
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
import pos_options as po                      # noqa: E402
from greeks import b76_delta                  # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'monthly_short_strangle_16d_45dte_manage_21dte_50pct'
    entry_time: str = os.environ.get('ENTRY_TIME', '15:00')
    entry_dte: int = int(os.environ.get('ENTRY_DTE', 45))
    dte_window: int = int(os.environ.get('DTE_WINDOW', 3))
    short_delta: float = float(os.environ.get('SHORT_DELTA', 0.16))
    skip_vix_above: float = float(os.environ.get('SKIP_VIX_ABOVE', 35))
    tp_pct: float = float(os.environ.get('TP_PCT', 50))
    loss_mult: float = float(os.environ.get('LOSS_MULT', 2.0))
    manage_dte: int = int(os.environ.get('MANAGE_DTE', 21))
    exit_time: str = os.environ.get('EXIT_TIME', '15:00')
    tested_delta: float = float(os.environ.get('TESTED_DELTA', 0.35))
    roll_to_delta: float = float(os.environ.get('ROLL_TO_DELTA', 0.3))
    max_rolls: int = int(os.environ.get('MAX_ROLLS', 1))
    check_every: int = 5
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_trade(d, E, cfg, days, t_end):
    ts = pd.Timestamp(f'{d} {cfg.entry_time}')
    p = po.prefix(E)
    legs, sold, bought = {}, 0.0, 0.0
    for typ in ('CE', 'PE'):
        K, _, _ = fm.strike_for_delta(d, E, ts, cfg.short_delta, typ)
        if K is None:
            return None
        e, est = fm.quote(d, E, K, typ, ts)
        if e is None:
            return None
        legs[typ] = [f'{p}{K}{typ}', K, e]
        sold += e
    C0 = sold
    realized, rolls, est_n, tot_n = 0.0, 0, 0, 0
    for day in [x for x in days if d <= x <= t_end.date()]:
        raw = fm.load_symbols(day, [L[0] for L in legs.values()])
        lo = ts if day == d else pd.Timestamp(f'{day} 09:15')
        hi = t_end if day == t_end.date() else pd.Timestamp(f'{day} 15:30')
        cols = {t: raw[L[0]][(raw[L[0]].index >= lo) & (raw[L[0]].index < hi)] for t, L in legs.items()}
        idx = sorted(set().union(*[c.index for c in cols.values()]))
        cols = {t: c.reindex(idx).ffill().bfill() for t, c in cols.items()}
        for t, L in legs.items():
            m = fm.EST.get((day, L[0]))
            if m is not None:
                mm = m[(m.index >= lo) & (m.index < hi)]
                est_n += int(mm.sum()); tot_n += len(mm)
        ms = None
        for i, t in enumerate(idx):
            unreal = lambda f: sum(L[2] - cols[k][f].iloc[i] for k, L in legs.items())
            pnl_open, pnl_worst, pnl_best = realized + unreal('Open'), realized + unreal('High'), realized + unreal('Low')
            if pnl_worst <= -cfg.loss_mult * C0:
                pnl = min(-cfg.loss_mult * C0, pnl_open)
                return dict(exit_ts=t, reason='stop', pnl=pnl, sold=sold, bought=bought + sum(L[2] for L in legs.values()) - (pnl - realized), rolls=rolls, est=est_n / max(tot_n, 1))
            if pnl_best >= cfg.tp_pct / 100 * C0:
                pnl = max(cfg.tp_pct / 100 * C0, pnl_open)
                return dict(exit_ts=t, reason='target', pnl=pnl, sold=sold, bought=bought + sum(L[2] for L in legs.values()) - (pnl - realized), rolls=rolls, est=est_n / max(tot_n, 1))
            if rolls < cfg.max_rolls and t.minute % cfg.check_every == 0 and i > 0:
                if ms is None:
                    ms = fm.minute_state(fm.chain_day(day, E), day, E)
                tt = t - pd.Timedelta(minutes=1)
                F = ms.F.get(tt, np.nan)
                if not np.isfinite(F):
                    continue
                T = fm.years_left([t], E)[0]
                dl = {k: abs(b76_delta(F, L[1], T, float(cols[k].Close.iloc[i - 1]), k)) for k, L in legs.items()}
                tested = [k for k, v in dl.items() if np.isfinite(v) and v >= cfg.tested_delta]
                if tested:
                    other = 'PE' if tested[0] == 'CE' else 'CE'
                    xo = float(cols[other].Open.iloc[i])
                    realized += legs[other][2] - xo
                    bought += xo
                    K2, _, _ = fm.strike_for_delta(day, E, t, cfg.roll_to_delta, other)
                    e2, _ = fm.quote(day, E, K2, other, t) if K2 else (None, None)
                    if e2 is None:
                        legs.pop(other)
                    else:
                        legs[other] = [f'{p}{K2}{other}', K2, e2]
                        sold += e2
                    rolls += 1
                    break
        else:
            continue
        # a roll happened mid-session: restart this session's loop with the new legs from that minute
        return _resume(d, E, cfg, days, t_end, legs, realized, sold, bought, rolls, C0, t, est_n, tot_n)
    x = {k: fm.quote(t_end.date(), E, L[1], k, t_end)[0] for k, L in legs.items()}
    if any(v is None for v in x.values()):
        return None
    pnl = realized + sum(L[2] - x[k] for k, L in legs.items())
    return dict(exit_ts=t_end, reason=f'{cfg.manage_dte} DTE manage', pnl=pnl, sold=sold, bought=bought + sum(x.values()), rolls=rolls, est=est_n / max(tot_n, 1))


def _resume(d, E, cfg, days, t_end, legs, realized, sold, bought, rolls, C0, t_from, est_n, tot_n):
    """After the roll: same target / stop on the entry credit, no more adjustments."""
    for day in [x for x in days if t_from.date() <= x <= t_end.date()]:
        raw = fm.load_symbols(day, [L[0] for L in legs.values()])
        lo = t_from + pd.Timedelta(minutes=1) if day == t_from.date() else pd.Timestamp(f'{day} 09:15')
        hi = t_end if day == t_end.date() else pd.Timestamp(f'{day} 15:30')
        cols = {k: raw[L[0]][(raw[L[0]].index >= lo) & (raw[L[0]].index < hi)] for k, L in legs.items()}
        idx = sorted(set().union(*[c.index for c in cols.values()]))
        cols = {k: c.reindex(idx).ffill().bfill() for k, c in cols.items()}
        for i, t in enumerate(idx):
            unreal = lambda f: sum(L[2] - cols[k][f].iloc[i] for k, L in legs.items())
            po_, pw, pb = realized + unreal('Open'), realized + unreal('High'), realized + unreal('Low')
            if pw <= -cfg.loss_mult * C0:
                pnl = min(-cfg.loss_mult * C0, po_)
                return dict(exit_ts=t, reason='stop', pnl=pnl, sold=sold, bought=bought + sum(L[2] for L in legs.values()) - (pnl - realized), rolls=rolls, est=est_n / max(tot_n, 1))
            if pb >= cfg.tp_pct / 100 * C0:
                pnl = max(cfg.tp_pct / 100 * C0, po_)
                return dict(exit_ts=t, reason='target', pnl=pnl, sold=sold, bought=bought + sum(L[2] for L in legs.values()) - (pnl - realized), rolls=rolls, est=est_n / max(tot_n, 1))
    x = {k: fm.quote(t_end.date(), E, L[1], k, t_end)[0] for k, L in legs.items()}
    if any(v is None for v in x.values()):
        return None
    pnl = realized + sum(L[2] - x[k] for k, L in legs.items())
    return dict(exit_ts=t_end, reason=f'{cfg.manage_dte} DTE manage', pnl=pnl, sold=sold, bought=bought + sum(x.values()), rolls=rolls, est=est_n / max(tot_n, 1))


def run_period(cfg, start, end):
    days = fm.trading_days(start - datetime.timedelta(days=10), end + datetime.timedelta(days=60))
    fm.setup(days)
    vix = fc.load('INDIAVIX')
    vixc = vix.groupby(vix.index.date).Close.last()
    trades, free_from = [], start
    for E in fm.monthly_expiries(days):
        win = [d for d in days if abs((E - d).days - cfg.entry_dte) <= cfg.dte_window and d >= free_from and start <= d <= end and d.weekday() < 5]
        if not win:
            continue
        d = win[0]
        pv = vixc[vixc.index < d]
        if len(pv) and pv.iloc[-1] >= cfg.skip_vix_above:
            continue
        xd = [x for x in days if (E - x).days >= cfg.manage_dte and pd.Timestamp(f'{x} {cfg.exit_time}') in fm.SPOT.index]
        t_end = pd.Timestamp(f'{xd[-1]} {cfg.exit_time}')
        if xd[-1] >= days[-1] or t_end <= pd.Timestamp(f'{d} {cfg.entry_time}'):
            continue
        r = run_trade(d, E, cfg, days, t_end)
        if r is None:
            print(f'  skipped {d}: no price'); continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = r['pnl'] * qty
        orders = 4 + 2 * r['rolls']
        brk, tax, slip = trade_costs(CHARGES, d, sell=r['sold'] * qty, buy=r['bought'] * qty, orders=orders, qty=qty)
        trades.append(dict(date=d, entry_time=pd.Timestamp(f'{d} {cfg.entry_time}'), exit_time=r['exit_ts'], side='short',
                           exit_reason=r['reason'], expiry=E, rolls=r['rolls'], qty=qty, orders=orders, est_pct=round(100 * r['est'], 1),
                           entry_px=0.0, exit_px=0.0, gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
        free_from = r['exit_ts'].date() + datetime.timedelta(days=1)
        print(f"    {d} → {r['exit_ts']:%Y-%m-%d %H:%M} {r['reason']} rolls {r['rolls']} gross ₹{gross:,.0f} est {100 * r['est']:.0f}%", flush=True)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period, note='next-monthly legs mostly model-priced, see est_pct')
