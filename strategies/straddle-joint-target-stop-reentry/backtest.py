"""Short straddle, combined-premium target / stop, re-entry — NIFTY intraday.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (09:20) sell the ATM call and put of the nearest weekly, 1 each.
    Target: call + put cost TARGET_PCT (20) % less than the credit; stop: they cost SL_MULTIPLIER (1.5)
            × the credit. Both on the combined premium, both legs closed together — at the level, or
            at the minute's open if that is already beyond it. The combined value is read at each
            minute's open and close (two legs' highs / lows are not simultaneous); a stop wins a tie.
    Re-entry: after a target or stop, a fresh ATM straddle REENTRY_DELAY_S (60 s) later, at most
            MAX_ENTRIES (3) a day, none after NO_ENTRY_AFTER (14:30). SKIP_EXPIRY_DAY off.
    Exit  : whatever is open at EXIT_TIME (15:15).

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
    name: str = 'short_straddle_combined_premium_sl_target_reentry'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    target_pct: float = float(os.environ.get('TARGET_PCT', 20))
    sl_multiplier: float = float(os.environ.get('SL_MULTIPLIER', 1.5))
    max_entries: int = int(os.environ.get('MAX_ENTRIES', 3))
    no_entry_after: str = os.environ.get('NO_ENTRY_AFTER', '14:30')
    reentry_delay_s: int = int(os.environ.get('REENTRY_DELAY_S', 60))
    skip_expiry_day: bool = os.environ.get('SKIP_EXPIRY_DAY', '0') == '1'
    strikes_otm: int = int(os.environ.get('STRIKES_OTM', 0))           # call ATM + n strikes, put ATM − n (0 = straddle)
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def straddle(day, t, t_end, cfg):
    k = day.atm(t)
    if k is None:
        return None
    off = cfg.strikes_otm * 50
    s = {'CE': day.sym(k + off, 'CE'), 'PE': day.sym(k - off, 'PE')}
    e = {c: day.at(s[c], t) for c in s}
    if None in e.values():
        return None
    C = e['CE'] + e['PE']
    b = {c: day.bars(s[c]) for c in s}
    idx = pd.date_range(t, t_end - pd.Timedelta(minutes=1), freq='1min')
    cols = {c: b[c].reindex(idx).ffill().fillna(e[c]) for c in s}
    up, dn = C * cfg.sl_multiplier, C * (1 - cfg.target_pct / 100)
    for i, ts in enumerate(idx):
        vo = cols['CE'].Open.iloc[i] + cols['PE'].Open.iloc[i]
        vc = cols['CE'].Close.iloc[i] + cols['PE'].Close.iloc[i]
        if max(vo, vc) >= up:
            return k, C, ts, max(up, vo), 'stop'
        if min(vo, vc) <= dn:
            return k, C, ts, min(dn, vo), 'target'
    x = sum(io.price_at_or_before(b[c], t_end) or e[c] for c in s)
    return k, C, t_end, x, 'time'


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok or (cfg.skip_expiry_day and day.dte == 0):
            continue
        t, t_end, t_last = (pd.Timestamp(f'{d} {x}') for x in (cfg.entry_time, cfg.exit_time, cfg.no_entry_after))
        qty = fc.lot(d, cfg.lot_mode)
        for n in range(cfg.max_entries):
            r = straddle(day, t, t_end, cfg)
            if r is None:
                break
            k, C, xt, X, why = r
            gross = (C - X) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=C * qty, buy=X * qty, orders=4, qty=qty)
            trades.append(dict(date=d, entry_time=t, exit_time=xt, side='short', exit_reason=why, strike=k, qty=qty, orders=4,
                               entry_px=round(C, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                               taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
            t = xt + pd.Timedelta(seconds=cfg.reentry_delay_s)
            if why == 'time' or t > t_last:
                break
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
