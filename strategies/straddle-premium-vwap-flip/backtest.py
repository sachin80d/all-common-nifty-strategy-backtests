"""Straddle premium below its own VWAP → sell — NIFTY intraday.

Rules (defaults in strategy.json):
    Entry : at every BAR_MINUTES (5) bar close 09:20..LAST_ENTRY_TIME (15:00), the straddle at the strike ATM then (nearest weekly):
            when its combined premium (call + put) closes the bar BELOW its own VWAP (Σ premium × (call + put volume) / Σ volume
            since the open), sell that call and put at the bar close (the next minute's open). EXPIRY_DAY_ONLY off.
    Stop  : each leg LEG_SL_PCT (50) % above its entry (at the level or the worse open); TRAIL_TO_COST: once one leg stops, the
            other's stop moves to its entry price.
    Exit  : the first later bar whose combined premium (same strike) closes ABOVE its VWAP buys back what is open; EXIT_TIME 15:15.
    Re-entry: on the next below-VWAP close at the strike then ATM, ≤ MAX_TRADES_PER_DAY (3); after a straddle ended by stops a bar
            must first close at / above VWAP. One trade row per straddle.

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
    name: str = 'straddle_premium_vwap_cross_sell'
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    leg_sl_pct: float = float(os.environ.get('LEG_SL_PCT', 50))
    trail_to_cost: bool = os.environ.get('TRAIL_TO_COST', '1') != '0'
    max_trades_per_day: int = int(os.environ.get('MAX_TRADES_PER_DAY', 3))
    last_entry_time: str = os.environ.get('LAST_ENTRY_TIME', '15:00')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    expiry_day_only: bool = os.environ.get('EXPIRY_DAY_ONLY', '0') == '1'
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def premium_vwap(day, k):
    """(combined close per minute, its running VWAP) for strike k; volume = call + put volume."""
    c, p = day.sym(k, 'CE'), day.sym(k, 'PE')
    ch = day.ch[day.ch.symbol.isin([c, p])]
    w = ch.pivot_table(index=ch.index, columns='symbol', values=['Close', 'Volume']).ffill()
    if ('Close', c) not in w or ('Close', p) not in w:
        return None, None
    prem = w[('Close', c)] + w[('Close', p)]
    vol = (w[('Volume', c)].fillna(0) + w[('Volume', p)].fillna(0)).clip(lower=1)
    return prem, (prem * vol).cumsum() / vol.cumsum()


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok or (cfg.expiry_day_only and day.dte != 0):
            continue
        t_end, t_last = pd.Timestamp(f'{d} {cfg.exit_time}'), pd.Timestamp(f'{d} {cfg.last_entry_time}')
        qty = fc.lot(d, cfg.lot_mode)
        closes = pd.date_range(pd.Timestamp(f'{d} 09:15') + pd.Timedelta(minutes=cfg.bar_minutes), t_last, freq=f'{cfg.bar_minutes}min')
        n, busy, need_reset, cache = 0, None, False, {}
        for ct in closes:
            if n >= cfg.max_trades_per_day or (busy is not None and ct <= busy):
                continue
            k = day.atm(ct)
            if k is None:
                continue
            if k not in cache:
                cache[k] = premium_vwap(day, k)
            prem, vw = cache[k]
            if prem is None:
                continue
            bt = ct - pd.Timedelta(minutes=1)
            if bt not in prem.index or not np.isfinite(vw.get(bt, np.nan)):
                continue
            below = prem[bt] < vw[bt]
            if need_reset:
                need_reset = not (prem[bt] >= vw[bt])
                continue
            if not below:
                continue
            s = {c: day.sym(k, c) for c in ('CE', 'PE')}
            e = {c: day.at(s[c], ct) for c in s}
            if None in e.values():
                continue
            # VWAP-cross exit time: first later bar close above VWAP
            later = [t for t in closes if t > ct] + [t_end]
            vx = next((t for t in later if t < t_end and (t - pd.Timedelta(minutes=1)) in prem.index
                       and prem[t - pd.Timedelta(minutes=1)] > vw[t - pd.Timedelta(minutes=1)]), None)
            stop_end = vx or t_end
            res = {}
            for c in s:
                h = io.short_leg_exit(day.bars(s[c]), e[c], ct, stop_end, e[c] * (1 + cfg.leg_sl_pct / 100))
                res[c] = h
            stopped = [c for c in res if res[c]]
            if cfg.trail_to_cost and len(stopped) == 1:
                o = 'PE' if stopped[0] == 'CE' else 'CE'
                h2 = io.short_leg_exit(day.bars(s[o]), e[o], res[stopped[0]][1] + pd.Timedelta(minutes=1), stop_end, e[o])
                if h2:
                    res[o] = h2
                    stopped.append(o)
            x, xt = {}, []
            for c in s:
                if res[c]:
                    x[c] = res[c][0]; xt.append(res[c][1])
                else:
                    x[c] = io.price_at_or_before(day.bars(s[c]), stop_end) or e[c]; xt.append(stop_end)
            why = 'leg stop at cost' if len(stopped) == 2 else ('close above VWAP' if vx else 'time')
            C, X = sum(e.values()), sum(x.values())
            gross = (C - X) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=C * qty, buy=X * qty, orders=4, qty=qty)
            trades.append(dict(date=d, entry_time=ct, exit_time=max(xt), side='short', exit_reason=why, strike=k, qty=qty, orders=4,
                               entry_px=round(C, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                               taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
            n += 1
            busy = max(xt)
            need_reset = len(stopped) == 2
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
