"""Monthly zero-cost futures collar — NIFTY: long future + bought put 1 % OTM + sold call at the put's premium.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (09:20) on each monthly series' first session: buy 1 near-month future, buy the put at the first listed strike ≤
            future × (1 − PUT_OTM_PCT 1 %), and sell the call above the future whose price is closest to the put's (CALL_SELECT
            premium_match; 'otm_pct' = the first strike ≥ future × (1 + CALL_OTM_PCT 2 %)). 1 each.
    Exit  : all three at EXIT_TIME (15:15) on the monthly expiry day. No stop (the put is the stop).

Options: far_month.py (the options lake, or Dhan MONTH/1 where it lacks the current monthly; Black-76 estimates for strikes without
a print — est_legs counts estimated prices).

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
    name: str = 'futures_collar_monthly_zero_cost'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    put_otm_pct: float = float(os.environ.get('PUT_OTM_PCT', 1.0))
    call_select: str = os.environ.get('CALL_SELECT', 'premium_match')
    call_otm_pct: float = float(os.environ.get('CALL_OTM_PCT', 2.0))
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
        sess = [d for d in days if prev and prev[-1] < d <= E and d.weekday() < 5]
        if not sess or not start <= sess[0] <= end:
            continue
        d, xd = sess[0], max(sess)
        ts, tx = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{xd} {cfg.exit_time}')
        F, fts = fc.price_at(f1, ts)
        Fx, fxt = fc.price_at(f1, tx)
        if F is None or Fx is None:
            continue
        kp = int(np.floor(F * (1 - cfg.put_otm_pct / 100) / 50) * 50)
        pe, a = fm.quote(d, E, kp, 'PE', ts)
        if pe is None:
            continue
        if cfg.call_select == 'premium_match':
            cands = [k for k in range(int(np.ceil(F / 50) * 50), int(F * 1.15), 50)]
            qs = [(k,) + fm.quote(d, E, k, 'CE', ts) for k in cands]
            qs = [q for q in qs if q[1] is not None]
            if not qs:
                continue
            kc, ce, b = min(qs, key=lambda q: abs(q[1] - pe))
        else:
            kc = int(np.ceil(F * (1 + cfg.call_otm_pct / 100) / 50) * 50)
            ce, b = fm.quote(d, E, kc, 'CE', ts)
        px, c1 = fm.quote(xd, E, kp, 'PE', tx)
        cx, c2 = fm.quote(xd, E, kc, 'CE', tx)
        if None in (ce, px, cx):
            continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = ((Fx - F) + (px - pe) + (ce - cx)) * qty
        b1, t1, s1 = trade_costs(CHARGES, d, sell=Fx * qty, buy=F * qty, orders=2, qty=qty, kind='future')
        b2, t2, s2 = trade_costs(CHARGES, d, sell=(px + ce) * qty, buy=(pe + cx) * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=fts, exit_time=fxt, side='long', exit_reason='monthly roll', expiry=E, put_strike=kp, call_strike=kc,
                           qty=qty, orders=6, entry_px=round(F, 2), exit_px=round(Fx, 2), est_legs=int(bool(a)) + int(bool(b)) + int(bool(c1)) + int(bool(c2)),
                           gross_pnl=round(gross, 2), slippage=s1 + s2, brokerage=b1 + b2, taxes=t1 + t2,
                           net_pnl=round(gross - s1 - s2 - b1 - b2 - t1 - t2, 2), margin=200_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
