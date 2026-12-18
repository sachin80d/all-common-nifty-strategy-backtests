"""Index covered call, 3 % OTM monthly — NIFTY: long near-month future + short call, one pair a series.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (09:20) on each monthly series' first session: buy 1 near-month future and sell 1 of
            that month's call at the first listed strike ≥ future × (1 + OTM_PCT 3 %).
    Exit  : both closed at EXIT_TIME (15:15) on the monthly expiry day; the next series opens a new pair.
            No stop.

The month's options come from far_month.py (the options lake, which holds the current monthly, with
Black-76 estimates for minutes a 3 %-OTM strike has no print); est flags record estimated prices.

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
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'covered_call_index_monthly_3pct_otm'
    otm_pct: float = float(os.environ.get('OTM_PCT', 3.0))
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    days = fm.trading_days(start - datetime.timedelta(days=40), end + datetime.timedelta(days=45))
    fm.setup(days)
    f1 = fc.load('NIFTY_F1')
    monthly = fm.monthly_expiries(days)
    trades = []
    for E in monthly:
        prev = [m for m in monthly if m < E]
        if not prev:
            continue
        sess = [d for d in days if prev[-1] < d <= E and d.weekday() < 5]
        if not sess or not start <= sess[0] <= end:
            continue
        d, xd = sess[0], max(x for x in days if x <= E and x.weekday() < 5)
        ts, tx = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{xd} {cfg.exit_time}')
        F, fts = fc.price_at(f1, ts)
        Fx, fxt = fc.price_at(f1, tx)
        if F is None or Fx is None:
            continue
        K = int(np.ceil(F * (1 + cfg.otm_pct / 100) / 50) * 50)
        ce, e_est = fm.quote(d, E, K, 'CE', ts)
        cx, x_est = fm.quote(xd, E, K, 'CE', tx)
        if ce is None or cx is None:
            print(f'  skipped {d}: no call price'); continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = ((Fx - F) + (ce - cx)) * qty
        b1, t1, s1 = trade_costs(CHARGES, d, sell=Fx * qty, buy=F * qty, orders=2, qty=qty, kind='future')
        b2, t2, s2 = trade_costs(CHARGES, d, sell=ce * qty, buy=cx * qty, orders=2, qty=qty)
        trades.append(dict(date=d, entry_time=fts, exit_time=fxt, side='long', exit_reason='monthly expiry', expiry=E, strike=K, qty=qty,
                           orders=4, entry_px=round(F, 2), exit_px=round(Fx, 2), call_entry=ce, call_exit=cx, call_entry_est=e_est,
                           call_exit_est=x_est, gross_pnl=round(gross, 2), slippage=s1 + s2, brokerage=b1 + b2, taxes=t1 + t2,
                           net_pnl=round(gross - s1 - s2 - b1 - b2 - t1 - t2, 2), margin=200_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
