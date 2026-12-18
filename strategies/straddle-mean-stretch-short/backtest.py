"""Sell the ATM straddle when its premium is rich vs its running intraday mean (or prints a new day low) — NIFTY weekly options.

Rules (defaults in strategy.json): every minute from 09:16, the combined premium (opens) of the straddle at the
strike that is ATM at that minute (nearest the parity forward, nearest weekly); running mean = the average of all earlier minutes. From
ENTRY_START to LAST_ENTRY (09:20..14:30), the first minute with premium ≥ (1 + DEV_PCT 5 %) × the running mean OR (NEW_LOW_TRIGGER) below
every earlier minute: sell that call and put, 1 lot each, at those opens. Stop: combined ≥ (1 + SL_PCT 10 %) × entry; target: ≤ (1 −
TP_PCT 20 %) × entry (each minute's open value, pos_options.walk on_opens); EXIT_TIME 15:15. One at a time; the next trigger is looked for
from the minute after an exit; ≤ MAX_TRADES_PER_DAY (3).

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
import pos_options as po                      # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'straddle_premium_deviation_from_intraday_mean'
    dev_pct: float = float(os.environ.get('DEV_PCT', 5.0))
    new_low_trigger: bool = os.environ.get('NEW_LOW_TRIGGER', '1') != '0'
    sl_pct: float = float(os.environ.get('SL_PCT', 10))
    tp_pct: float = float(os.environ.get('TP_PCT', 20))
    entry_start: str = os.environ.get('ENTRY_START', '09:20')
    last_entry: str = os.environ.get('LAST_ENTRY', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    max_trades_per_day: int = int(os.environ.get('MAX_TRADES_PER_DAY', 3))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok:
            continue
        fs = day.fwd_series()
        prem = {}
        for tb in day.open.index:
            t = tb
            if t < pd.Timestamp(f'{d} 09:16') or t > pd.Timestamp(f'{d} {cfg.last_entry}'):
                continue
            F = fs.get(t - pd.Timedelta(minutes=1), np.nan)
            if not np.isfinite(F):
                continue
            k = min(day.strikes, key=lambda x: abs(x - F))
            c, p = day.open.at[t, day.sym(k, 'CE')] if day.sym(k, 'CE') in day.open else np.nan,                 day.open.at[t, day.sym(k, 'PE')] if day.sym(k, 'PE') in day.open else np.nan
            if np.isfinite(c) and np.isfinite(p):
                prem[t] = (k, c, p)
        ts_list = sorted(prem)
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        free, n = None, 0
        for j, t in enumerate(ts_list):
            if t < pd.Timestamp(f'{d} {cfg.entry_start}') or n >= cfg.max_trades_per_day or (free and t < free):
                continue
            prev = [prem[x][1] + prem[x][2] for x in ts_list[:j]]
            if not prev:
                continue
            k, c, p = prem[t]
            v = c + p
            if not (v >= (1 + cfg.dev_pct / 100) * np.mean(prev) or (cfg.new_low_trigger and v < min(prev))):
                continue
            legs = {'C': (day.sym(k, 'CE'), -1), 'P': (day.sym(k, 'PE'), -1)}
            r = po.walk(legs, {'C': c, 'P': p}, t, t_end, stop_value=(1 + cfg.sl_pct / 100) * v, target_value=(1 - cfg.tp_pct / 100) * v,
                        on_opens=True)
            if r is None:
                continue
            X = sum(r['exit_px'].values())
            qty = fc.lot(d, cfg.lot_mode)
            gross = (v - X) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=v * qty, buy=X * qty, orders=4, qty=qty)
            trades.append(dict(date=d, entry_time=t, exit_time=r['exit_ts'], side='short', exit_reason=r['reason'], strike=k, qty=qty, orders=4,
                               entry_px=round(v, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                               net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
            n += 1
            free = r['exit_ts'] + pd.Timedelta(minutes=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
