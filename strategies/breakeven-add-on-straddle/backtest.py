"""Monthly delta-neutral short straddle, adjusted at the same strike whenever the future breaches a breakeven — NIFTY options.

Rules (defaults in strategy.json; LOWER_ACTION sell_call): at ENTRY_TIME (09:30) on the first session whose nearest
monthly has ≥ MIN_DTE (20) days left and was not traded yet, sell PUT_LOTS (2) lots of the ATM put (50-point strike nearest the parity
forward) and round(2 × |put delta| / call delta) lots of the ATM call (Black-76 on that minute's forward). Breakevens from the position as it
stands: K = strike, C = net cash taken (credits − every buy), upper = K + C / short-call units, lower = K − C / short-put units. Every
CHECK_MIN (5) minutes on NIFTY_F1 (close of the bar ending then): above upper → buy one lot of the call at the same strike; below lower →
sell one lot of the call (buy_put: buy back one put lot). ≤ MAX_ADJUSTMENTS (6) a cycle, COOLDOWN_MIN (30) between. Exit EXIT_TIME (15:15)
EXIT_SESSIONS (2) sessions before the expiry. No stop / target. Options priced from the lakes or the far-month Black-76 estimate.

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
import pos_options as po                      # noqa: E402
from greeks import b76_delta                  # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'short_straddle_breakeven_breach_same_strike_adjustment'
    put_lots: int = int(os.environ.get('PUT_LOTS', 2))
    min_dte: int = int(os.environ.get('MIN_DTE', 20))
    entry_time: str = os.environ.get('ENTRY_TIME', '09:30')
    check_min: int = int(os.environ.get('CHECK_MIN', 5))
    lower_action: str = os.environ.get('LOWER_ACTION', 'sell_call')
    max_adjustments: int = int(os.environ.get('MAX_ADJUSTMENTS', 6))
    cooldown_min: int = int(os.environ.get('COOLDOWN_MIN', 30))
    exit_sessions: int = int(os.environ.get('EXIT_SESSIONS', 2))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    days = fm.trading_days(start - datetime.timedelta(days=5), end + datetime.timedelta(days=60))
    fm.setup(days)
    mexp = fm.monthly_expiries(days)
    f1 = fc.load('NIFTY_F1')
    trades, done, free = [], set(), start
    for d in [x for x in days if start <= x <= end]:
        if d < free:
            continue
        E = next((e for e in mexp if (e - d).days >= cfg.min_dte and e not in done), None)
        if E is None:
            continue
        done.add(E)
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        ch = fm.chain_day(d, E)
        if ch.empty:
            continue
        F = fm.minute_state(ch, d, E).F.get(ts - pd.Timedelta(minutes=1), np.nan)
        if not np.isfinite(F):
            continue
        K = int(round(F / 50) * 50)
        c0, _ = fm.quote(d, E, K, 'CE', ts)
        p0, _ = fm.quote(d, E, K, 'PE', ts)
        if c0 is None or p0 is None:
            continue
        T = fm.years_left([ts], E)[0]
        dc, dp = b76_delta(F, K, T, c0, 'CE'), abs(b76_delta(F, K, T, p0, 'PE'))
        call_lots = int(round(cfg.put_lots * dp / dc)) if np.isfinite(dc) and np.isfinite(dp) and dc > 0 else cfg.put_lots
        ls = fc.lot(d, cfg.lot_mode)
        nc, np_ = -call_lots, -cfg.put_lots                       # signed lots
        cash = (call_lots * c0 + cfg.put_lots * p0) * ls
        sells, buys, orders, adj = cash, 0.0, 2, 0
        sess_e = [x for x in days if x <= E]
        xd = sess_e[-1 - cfg.exit_sessions]
        t_end = pd.Timestamp(f'{xd} {cfg.exit_time}')
        last_adj = None
        for x in [y for y in days if d <= y <= xd]:
            g = f1[f1.index.date == x]
            for tb, cl in zip(g.index, g.Close.values):
                t = tb + pd.Timedelta(minutes=1)
                if t <= ts or t >= t_end or t.minute % cfg.check_min or adj >= cfg.max_adjustments:
                    continue
                if last_adj and t < last_adj + pd.Timedelta(minutes=cfg.cooldown_min):
                    continue
                shc, shp = -min(nc, 0) * ls, -min(np_, 0) * ls
                upper = K + cash / shc if shc > 0 else np.inf
                lower = K - cash / shp if shp > 0 else -np.inf
                act = 'buy_call' if cl > upper else (cfg.lower_action if cl < lower else None)
                if act is None:
                    continue
                typ = 'CE' if act != 'buy_put' else 'PE'
                px, _ = fm.quote(x, E, K, typ, t)
                if px is None:
                    continue
                if act == 'buy_call':
                    nc += 1; cash -= px * ls; buys += px * ls
                elif act == 'sell_call':
                    nc -= 1; cash += px * ls; sells += px * ls
                else:
                    np_ += 1; cash -= px * ls; buys += px * ls
                adj += 1; orders += 1; last_adj = t
        xc, _ = fm.quote(xd, E, K, 'CE', t_end)
        xp, _ = fm.quote(xd, E, K, 'PE', t_end)
        if xc is None or xp is None:
            print(f'  skipped {d}: exit not priced'); continue
        close_val = (nc * xc + np_ * xp) * ls                     # negative for a net short book
        gross = cash + close_val
        buys += max(0, -nc) * xc * ls + max(0, -np_) * xp * ls
        sells += max(0, nc) * xc * ls + max(0, np_) * xp * ls
        orders += int(nc != 0) + int(np_ != 0)
        qty = ls * cfg.put_lots
        brk, tax, slip = trade_costs(CHARGES, d, sell=sells, buy=buys, orders=orders, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=t_end, side='short', exit_reason='pre-expiry exit', expiry=E, strike=K,
                           call_lots=call_lots, adjustments=adj, qty=qty, orders=orders, entry_px=round(c0 + p0, 2), exit_px=round(xc + xp, 2),
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2),
                           margin=round(140_000 * max(call_lots, cfg.put_lots))))
        print(f'    {d} {E} K={K} calls {call_lots} adj {adj} → {t_end} gross ₹{gross:,.0f}', flush=True)
        free = xd + datetime.timedelta(days=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period, note="monthly legs partly model-priced (far-month lake / Black-76)")
