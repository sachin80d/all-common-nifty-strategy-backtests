"""Overnight short ATM straddle, close to open — NIFTY.

Rules (defaults in strategy.json):
    Entry : every session ENTRY_MIN_BEFORE_CLOSE (5) minutes before the close (15:25), sell the ATM call
            and put of the nearest weekly that does not expire that day, 1 each. SKIP_INTO_EXPIRY (off)
            would skip nights before that weekly's expiry.
    Exit  : buy both back at EXIT_TIME (09:20) the next session. No stop / target.

    python backtest.py 2021-10-01 2026-09-30
"""
import datetime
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
    name: str = 'overnight_short_options_close_to_open'
    entry_min_before_close: int = int(os.environ.get('ENTRY_MIN_BEFORE_CLOSE', 5))
    exit_time: str = os.environ.get('EXIT_TIME', '09:20')
    skip_into_expiry: bool = os.environ.get('SKIP_INTO_EXPIRY', '0') == '1'
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    days = io.sessions(start, end + datetime.timedelta(days=7))
    trades, skips = [], 0
    for d, n in zip(days, days[1:]):
        if d > end:
            break
        day = io.Day(d, min_dte=1)
        if not day.ok:
            skips += 1; continue
        if cfg.skip_into_expiry and day.expiry == n:
            continue
        ts = pd.Timestamp(f'{d} 15:30') - pd.Timedelta(minutes=cfg.entry_min_before_close)
        k = day.atm(ts)
        e = {c: day.at(day.sym(k, c), ts) for c in ('CE', 'PE')} if k else {}
        nd = io.Day(n, label=day.label)
        tx = pd.Timestamp(f'{n} {cfg.exit_time}')
        x = {c: nd.at(nd.sym(k, c), tx) for c in ('CE', 'PE')} if k and nd.ok else {}
        if not e or not x or None in e.values() or None in x.values():
            skips += 1; continue
        qty = fc.lot(d, cfg.lot_mode)
        C, X = sum(e.values()), sum(x.values())
        gross = (C - X) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=C * qty, buy=X * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=tx, side='short', exit_reason='next-morning buy-back', strike=k, expiry=day.expiry,
                           qty=qty, orders=4, entry_px=round(C, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip,
                           brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
    if skips:
        print(f'  skipped {skips} nights (no chain / price)')
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
