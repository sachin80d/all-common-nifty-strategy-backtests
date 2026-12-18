"""Expiry day: follow the writers — sell the strike adding the most OI while its price falls — NIFTY weekly options, intraday.

Rules (defaults in strategy.json): only on the nearest weekly's last session. Every SCAN_EVERY_MIN (1) minute
SCAN_FROM..LAST_ENTRY (09:45..14:30), calls and puts STRIKES_AROUND (10) strikes either side of ATM (nearest the parity forward). A
strike qualifies when its OI, as it stood OI_LAG_S (60 s) earlier (the close of the bar two minutes back), is ≥ OI_THRESHOLD_LOTS (20,000)
lots above its first bar's OI (lots = the exchange lot size of the day), and its price (last close) is below its close
FALL_LOOKBACK_MIN (15) minutes earlier. Sell 1 lot of the one with the largest OI addition at that minute's open; skipped under
MIN_PREMIUM (2). Stop: it trades back up to its own high of the day so far as at entry (the level, or the worse open). Exit early when the
(lagged) OI addition falls below EXIT_OI_LOTS (10,000) lots, at that minute's open; else the session's last print. One position at a
time, ≤ MAX_TRADES (2) a day.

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
from costs import strategy_charges, trade_costs, nifty_lot   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'expiry_day_oi_change_writer_follow_sell'
    scan_from: str = os.environ.get('SCAN_FROM', '09:45')
    last_entry: str = os.environ.get('LAST_ENTRY', '14:30')
    scan_every_min: int = int(os.environ.get('SCAN_EVERY_MIN', 1))
    strikes_around: int = int(os.environ.get('STRIKES_AROUND', 10))
    oi_threshold_lots: float = float(os.environ.get('OI_THRESHOLD_LOTS', 20000))
    exit_oi_lots: float = float(os.environ.get('EXIT_OI_LOTS', 10000))
    oi_lag_s: int = int(os.environ.get('OI_LAG_S', 60))
    fall_lookback_min: int = int(os.environ.get('FALL_LOOKBACK_MIN', 15))
    min_premium: float = float(os.environ.get('MIN_PREMIUM', 2.0))
    max_trades: int = int(os.environ.get('MAX_TRADES', 2))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    trades = []
    lag = pd.Timedelta(minutes=1 + cfg.oi_lag_s // 60)
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok or day.expiry != d or 'OI' not in day.ch:
            continue
        ls = nifty_lot(d)
        oi = day.ch[day.ch.OI > 0].pivot_table(index=day.ch[day.ch.OI > 0].index, columns='symbol', values='OI').ffill()
        if oi.empty:
            continue
        add = (oi - oi.bfill().iloc[0]) / ls
        cl = day.close.ffill()
        hi = day.ch.pivot_table(index=day.ch.index, columns='symbol', values='High').cummax().ffill()
        free, n = None, 0
        for ts in pd.date_range(f'{d} {cfg.scan_from}', f'{d} {cfg.last_entry}', freq=f'{cfg.scan_every_min}min'):
            if n >= cfg.max_trades or (free and ts < free):
                continue
            k = day.atm(ts)
            if k is None:
                continue
            i = day.strikes.index(k)
            ks = day.strikes[max(0, i - cfg.strikes_around): i + cfg.strikes_around + 1]
            ta_, tc, tp = ts - lag, ts - pd.Timedelta(minutes=1), ts - pd.Timedelta(minutes=1 + cfg.fall_lookback_min)
            if ta_ not in add.index or tc not in cl.index or tp not in cl.index:
                continue
            best = None
            for kk in ks:
                for typ in ('CE', 'PE'):
                    s = day.sym(kk, typ)
                    if s not in add or s not in cl:
                        continue
                    a = add.at[ta_, s]
                    if np.isfinite(a) and a >= cfg.oi_threshold_lots and cl.at[tc, s] < cl.at[tp, s] and (best is None or a > best[0]):
                        best = (a, s)
            if best is None:
                continue
            s = best[1]
            e = day.at(s, ts)
            if not e or e < cfg.min_premium:
                continue
            stop = float(hi.at[tc, s])
            bb = day.bars(s)
            w = bb[bb.index >= ts]
            out = None
            for t, o, h in zip(w.index, w.Open.values, w.High.values):
                if t > ts:
                    al = add[s].get(t - lag, np.nan)
                    if np.isfinite(al) and al < cfg.exit_oi_lots:
                        out = (t, float(o), 'OI unwinding'); break
                if h >= stop:
                    out = (t, stop if t == ts else max(stop, float(o)), 'day-high stop'); break
            if out is None:
                out = (w.index[-1], float(w.Close.iloc[-1]), 'settlement')
            qty = fc.lot(d, cfg.lot_mode)
            gross = (e - out[1]) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=e * qty, buy=out[1] * qty, orders=2, qty=qty)
            trades.append(dict(date=d, entry_time=ts, exit_time=out[0], side='short', exit_reason=out[2], symbol=s, oi_add_lots=round(best[0]),
                               qty=qty, orders=2, entry_px=round(e, 2), exit_px=round(out[1], 2), gross_pnl=round(gross, 2), slippage=slip,
                               brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
            n += 1
            free = out[0] + pd.Timedelta(minutes=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
