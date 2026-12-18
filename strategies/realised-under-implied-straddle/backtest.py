"""Sell the ATM straddle when the forecast 1-hour move is below the move the straddle prices — NIFTY weekly options, intraday.

Rules (defaults in strategy.json):
    Moves : every CHECK_MIN (5) minutes, at instant ts: forecast = 0.8 × st.dev. of the last RV_MINUTES (60) NIFTY_F1 1-min log
            returns (bars ending by ts, across sessions, the overnight gap included) × sqrt(60) × F1 price; priced = ATM straddle (strike nearest the parity
            forward, opens at ts) × sqrt(60 / trading minutes left to expiry 15:30, 375 a session). ratio = forecast / priced.
    Entry : ENTRY_FROM (09:20) to LAST_ENTRY (14:30), flat and ratio < ENTER_RATIO (0.9): sell that ATM call and put, 1 lot each.
            One straddle at a time; COOLDOWN_MIN (5) after any exit before the next check may enter.
    Exits : per leg — its premium rises by clip(SL_MOVE_MULT 1.25 × forecast × 0.5, LEG_SL_MIN_PCT 15 %..LEG_SL_MAX_PCT 80 % of its
            entry) points (the level or the worse open) closes the whole straddle (the other leg at that minute's close); at each
            minute's open — combined loss ≥ clip(1.25 × forecast / premium, 10 %..50 %) × premium; breakeven — after a gain of
            BE_AFTER_PCT (15) %, the gain is gone; target — a gain of TP_PCT (40) %; ratio > EXIT_RATIO (1.1) at a 5-minute check.
            Everything at EXIT_TIME (15:15).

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
    name: str = 'straddle_expected_move_vs_priced_move_filter'
    enter_ratio: float = float(os.environ.get('ENTER_RATIO', 0.9))
    exit_ratio: float = float(os.environ.get('EXIT_RATIO', 1.1))
    rv_minutes: int = int(os.environ.get('RV_MINUTES', 60))
    check_min: int = int(os.environ.get('CHECK_MIN', 5))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:20')
    last_entry: str = os.environ.get('LAST_ENTRY', '14:30')
    cooldown_min: int = int(os.environ.get('COOLDOWN_MIN', 5))
    sl_move_mult: float = float(os.environ.get('SL_MOVE_MULT', 1.25))
    leg_sl_min_pct: float = float(os.environ.get('LEG_SL_MIN_PCT', 15))
    leg_sl_max_pct: float = float(os.environ.get('LEG_SL_MAX_PCT', 80))
    comb_sl_min_pct: float = float(os.environ.get('COMB_SL_MIN_PCT', 10))
    comb_sl_max_pct: float = float(os.environ.get('COMB_SL_MAX_PCT', 50))
    tp_pct: float = float(os.environ.get('TP_PCT', 40))
    be_after_pct: float = float(os.environ.get('BE_AFTER_PCT', 15))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    f1 = f1[(f1.index.date >= start - datetime.timedelta(days=7)) & (f1.index.date <= end)]
    lr = np.log(f1.Close).diff()                                       # consecutive 1-min closes (the overnight gap included)
    sd = lr.rolling(cfg.rv_minutes).std().reindex(f1.index)           # through bar t (known at t + 1 min), across sessions
    all_days = io.sessions(start - datetime.timedelta(days=7), end + datetime.timedelta(days=30))
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok:
            continue
        g = f1[f1.index.date == d]
        if g.empty:
            continue
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        after = sum(1 for x in all_days if d < x <= day.expiry)

        def ratio(ts):
            tb = ts - pd.Timedelta(minutes=1)
            if tb not in sd.index or not np.isfinite(sd[tb]):
                return None, None, None
            fc_ = 0.8 * sd[tb] * np.sqrt(60) * f1.Close[tb]
            k = day.atm(ts)
            if k is None:
                return None, None, None
            c, p = day.at(day.sym(k, 'CE'), ts), day.at(day.sym(k, 'PE'), ts)
            if not c or not p:
                return None, None, None
            left = max((pd.Timestamp(f'{d} 15:30') - ts).total_seconds() / 60, 1) + 375 * after
            return fc_ / ((c + p) * np.sqrt(60 / left)), fc_, (k, c, p)

        checks = pd.date_range(pd.Timestamp(f'{d} {cfg.entry_from}'), pd.Timestamp(f'{d} {cfg.last_entry}'), freq=f'{cfg.check_min}min')
        free = checks[0]
        for ts in checks:
            if ts < free:
                continue
            r, fcast, kk = ratio(ts)
            if r is None or r >= cfg.enter_ratio:
                continue
            k, ce, pe = kk
            prem = ce + pe
            bars = {t: day.bars(day.sym(k, t)) for t in ('CE', 'PE')}
            ent = {'CE': ce, 'PE': pe}
            stop = {t: ent[t] + float(np.clip(cfg.sl_move_mult * fcast * 0.5, cfg.leg_sl_min_pct / 100 * ent[t], cfg.leg_sl_max_pct / 100 * ent[t])) for t in ent}
            comb = float(np.clip(cfg.sl_move_mult * fcast / prem, cfg.comb_sl_min_pct / 100, cfg.comb_sl_max_pct / 100)) * prem
            idx = sorted(set(bars['CE'].index) | set(bars['PE'].index))
            idx = [t for t in idx if ts <= t < t_end]
            cols = {t: bars[t].reindex(idx).ffill().fillna(ent[t]) for t in ent}
            out, reason, armed = {}, None, False
            for i, t in enumerate(idx):
                both = len(out) == 0
                if both and i > 0:
                    v = sum(cols[x].Open.iloc[i] for x in ent)
                    gain = prem - v
                    why = None
                    if gain <= -comb:
                        why = 'combined stop'
                    elif armed and gain <= 0:
                        why = 'breakeven stop'
                    elif gain >= cfg.tp_pct / 100 * prem:
                        why = 'target'
                    elif t.minute % cfg.check_min == 0 and t > ts:
                        rr = ratio(t)[0]
                        if rr is not None and rr > cfg.exit_ratio:
                            why = 'forecast above priced'
                    if why:
                        out = {x: (float(cols[x].Open.iloc[i]), t) for x in ent}; reason = why; break
                hit = [x for x in ent if cols[x].High.iloc[i] >= stop[x]]
                if hit:
                    out = {x: ((stop[x] if t == ts else max(stop[x], float(cols[x].Open.iloc[i]))) if x in hit else float(cols[x].Close.iloc[i]), t)
                           for x in ent}
                    reason = 'leg stop'; break
                if both:
                    armed = armed or prem - sum(cols[x].Close.iloc[i] for x in ent) >= cfg.be_after_pct / 100 * prem
            for x in ent:
                if x not in out:
                    out[x] = (io.price_at_or_before(bars[x], t_end), t_end)
            if any(v[0] is None for v in out.values()):
                break
            reason = reason or 'time'
            X = sum(v[0] for v in out.values())
            qty = fc.lot(d, cfg.lot_mode)
            gross = (prem - X) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=prem * qty, buy=X * qty, orders=4, qty=qty)
            xt = max(v[1] for v in out.values())
            trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='short', exit_reason=reason, strike=k, ratio=round(r, 3), qty=qty, orders=4,
                               entry_px=round(prem, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                               taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
            free = xt + pd.Timedelta(minutes=cfg.cooldown_min)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
