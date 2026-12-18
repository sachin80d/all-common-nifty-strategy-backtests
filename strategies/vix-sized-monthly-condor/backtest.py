"""Monthly iron condor at the VIX one-month move — NIFTY, held to the monthly expiry.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (09:30) on each monthly series' first session, that month's options. Move = K_SD (1) ×
            India VIX (previous close) / 100 / sqrt(12). Sell the call at the strike nearest spot × (1 + move)
            and the put nearest spot × (1 − move); buy the call WING_STRIKES × WING_STEP (300) points above and
            the put 300 below. 1 each.
    Exits : STOP_MULT / TARGET_PCT (0 = none); EXIT_TIME (15:15) on the monthly expiry day.

Options: far_month.py (the options lake, or Dhan MONTH/1 where the lake lacks the current monthly; Black-76
estimates for strikes without a print — est_legs counts estimated entry / exit prices).

    python backtest.py 2021-10-01 2026-09-30
"""
import datetime
import math
import os
import sys
from dataclasses import dataclass

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import far_month as fm                        # noqa: E402
import fut_common as fc                       # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'monthly_iron_condor_vix_sqrt12_bounds'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:30')
    k_sd: float = float(os.environ.get('K_SD', 1.0))
    wing_strikes: int = int(os.environ.get('WING_STRIKES', 3))
    wing_step: int = int(os.environ.get('WING_STEP', 100))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    days = fm.trading_days(start - datetime.timedelta(days=40), end + datetime.timedelta(days=45))
    fm.setup(days)
    spot = fc.load('NIFTY')
    vix = fc.load('INDIAVIX')
    vixc = vix.groupby(vix.index.date).Close.last()
    monthly = fm.monthly_expiries(days)
    trades = []
    for E in monthly:
        prev = [m for m in monthly if m < E]
        sess = [d for d in days if prev and prev[-1] < d <= E and d.weekday() < 5]
        if not sess or not start <= sess[0] <= end:
            continue
        d, xd = sess[0], max(sess)
        ts, tx = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{xd} {cfg.exit_time}')
        S = spot[spot.index < ts].Close.iloc[-1]
        v = vixc[vixc.index < d].iloc[-1]
        mv = cfg.k_sd * v / 100 / math.sqrt(12)
        sc, sp = round(S * (1 + mv) / 50) * 50, round(S * (1 - mv) / 50) * 50
        W = cfg.wing_strikes * cfg.wing_step
        legs = {'SC': (sc, 'CE', -1), 'LC': (sc + W, 'CE', 1), 'SP': (sp, 'PE', -1), 'LP': (sp - W, 'PE', 1)}
        e, x, est = {}, {}, 0
        for n, (k, t, _) in legs.items():
            e[n], e1 = fm.quote(d, E, k, t, ts)
            x[n], x1 = fm.quote(xd, E, k, t, tx)
            est += bool(e1) + bool(x1)
        if None in e.values() or None in x.values():
            print(f'  skipped {d}: no price'); continue
        qty = fc.lot(d, cfg.lot_mode)
        credit = sum(-sg * e[n] for n, (_, _, sg) in legs.items())
        gross = sum(-sg * (e[n] - x[n]) for n, (_, _, sg) in legs.items()) * qty
        sell = sum(e[n] if sg < 0 else x[n] for n, (_, _, sg) in legs.items()) * qty
        buy = sum(x[n] if sg < 0 else e[n] for n, (_, _, sg) in legs.items()) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=8, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=tx, side='short', exit_reason='monthly expiry', expiry=E, short_call=sc,
                           short_put=sp, qty=qty, orders=8, entry_px=round(credit, 2), exit_px=round(sum(-sg * x[n] for n, (_, _, sg) in legs.items()), 2),
                           est_legs=est, gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=65_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
