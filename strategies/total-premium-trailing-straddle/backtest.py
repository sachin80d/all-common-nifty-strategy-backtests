"""Short straddle, combined-premium trailing stop, re-entry on a new ATM — NIFTY intraday.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (09:20) sell the ATM call and put of the nearest weekly, 1 each.
    Stop  : on the combined premium, first INITIAL_SL_PCT (5) % above the credit. Once it has fallen
            TO_COST_AFTER_DECAY_PCT (5) % below the credit the stop moves to cost, then sits TRAIL_BUFFER_PCT (5) %
            of the credit above the lowest combined premium seen (only moving down). Both legs close together.
    Re-entry: after a stop / trail exit, a fresh ATM straddle once the ATM strike differs from the one just traded,
            ≤ MAX_CYCLES (3) a day, none after NO_ENTRY_AFTER (14:30). Exit: EXIT_TIME 15:15.
Combined premium read at each minute's open and close; within the minute its peak for the stop test is one leg's
high plus the other's low (the legs move against each other). Exits fill at the stop level, or the open on a gap.

    python backtest.py 2021-10-01 2026-09-30
"""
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
    name: str = 'straddle_combined_premium_trailing_sl'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    initial_sl_pct: float = float(os.environ.get('INITIAL_SL_PCT', 5))
    to_cost_after_decay_pct: float = float(os.environ.get('TO_COST_AFTER_DECAY_PCT', 5))
    trail_buffer_pct: float = float(os.environ.get('TRAIL_BUFFER_PCT', 5))
    max_cycles: int = int(os.environ.get('MAX_CYCLES', 3))
    no_entry_after: str = os.environ.get('NO_ENTRY_AFTER', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok:
            continue
        t, t_end, t_last = (pd.Timestamp(f'{d} {x}') for x in (cfg.entry_time, cfg.exit_time, cfg.no_entry_after))
        qty = fc.lot(d, cfg.lot_mode)
        last_k, n = None, 0
        while n < cfg.max_cycles and t <= t_last:
            k = day.atm(t)
            if k is None:
                break
            if last_k is not None and k == last_k:                # wait for the ATM strike to change
                nxt = [x for x in day.close.index if x > t and x <= t_last]
                moved = next((x for x in nxt if day.atm(x + pd.Timedelta(minutes=1)) != last_k), None)
                if moved is None:
                    break
                t = moved + pd.Timedelta(minutes=1)
                continue
            s = {c: day.sym(k, c) for c in ('CE', 'PE')}
            e = {c: day.at(s[c], t) for c in s}
            if None in e.values():
                break
            C = sum(e.values())
            idx = pd.date_range(t, t_end - pd.Timedelta(minutes=1), freq='1min')
            cols = {c: day.bars(s[c]).reindex(idx).ffill().fillna(e[c]) for c in s}
            stop, low, trail, out = C * (1 + cfg.initial_sl_pct / 100), C, False, None
            for i, ts in enumerate(idx):
                ce, pe = cols['CE'], cols['PE']
                peak = max(ce.High.iloc[i] + pe.Low.iloc[i], ce.Low.iloc[i] + pe.High.iloc[i])   # legs move against each other
                for f in ('Open', 'Peak', 'Close'):
                    v = peak if f == 'Peak' else ce[f].iloc[i] + pe[f].iloc[i]
                    if v >= stop:
                        out = (ts, stop if f != 'Open' else v, 'trail' if trail else 'stop'); break
                    if f == 'Peak':
                        continue
                    low = min(low, v)
                    if low <= C * (1 - cfg.to_cost_after_decay_pct / 100):
                        trail = True
                        stop = min(stop, C, low + C * cfg.trail_buffer_pct / 100)
                if out:
                    break
            if out is None:
                out = (t_end, sum(io.price_at_or_before(day.bars(s[c]), t_end) or e[c] for c in s), 'time')
            xt, X, why = out
            gross = (C - X) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=C * qty, buy=X * qty, orders=4, qty=qty)
            trades.append(dict(date=d, entry_time=t, exit_time=xt, side='short', exit_reason=why, strike=k, qty=qty, orders=4,
                               entry_px=round(C, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                               taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
            n += 1
            if why == 'time':
                break
            last_k, t = k, xt + pd.Timedelta(minutes=1)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
