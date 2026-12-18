"""FII cash-flow selling streak → short NIFTY futures — positional, 3 sessions.

Rules (defaults in strategy.json):
    Signal: FII provisional cash-market net (₹ crore, fut_common.fii_cash, published each evening so usable from the next
            session). MODE streak: FII net sellers on each of the last STREAK_DAYS (5) published sessions and their total ≤
            −STREAK_CUM_CR (10,000) → SHORT; the sessions must all come after the last one that triggered. ('magnitude'
            needs DII flows, which this repo does not keep.)
    Entry : ENTRY_TIME (09:20), 1 near-month future; one trade at a time; never on a futures expiry day.
    Stop  : ATR_MULT (1) × daily ATR(ATR_N 14) as of yesterday from the entry (at the level or the worse open).
    Exit  : EXIT_TIME (15:15) on the HOLD_DAYS (3)-rd session after entry; a hold reaching the contract's expiry ends there.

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
import ta                                     # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'fii_dii_cash_flow_streak_signal'
    mode: str = os.environ.get('MODE', 'streak')
    streak_days: int = int(os.environ.get('STREAK_DAYS', 5))
    streak_cum_cr: float = float(os.environ.get('STREAK_CUM_CR', 10000))
    hold_days: int = int(os.environ.get('HOLD_DAYS', 3))
    atr_n: int = int(os.environ.get('ATR_N', 14))
    atr_mult: float = float(os.environ.get('ATR_MULT', 1.0))
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=40)) & (m1.index.date <= end + datetime.timedelta(days=10))]
    dd = ta.daily(m1)
    atr = ta.atr(dd, cfg.atr_n)
    atr.index = atr.index.date
    fii = fc.fii_cash()
    rolls = set(fc.f1_roll_days())
    days = sorted(set(m1.index.date))
    by_day = {k: g for k, g in m1.groupby(m1.index.date)}
    trades, free, last_trig = [], start, None
    for k, d in enumerate(days):
        if d < max(start, free) or d > end or d in rolls:
            continue
        pub = fii[fii.index < d]
        if last_trig is not None:
            pub = pub[pub.index > last_trig]
        w = pub.tail(cfg.streak_days)
        if len(w) < cfg.streak_days or not (w < 0).all() or w.sum() > -cfg.streak_cum_cr:
            continue
        last_trig = w.index[-1]
        side = -1
        g = by_day[d]
        ep, et = fc.price_at(g, pd.Timestamp(f'{d} {cfg.entry_time}'))
        if ep is None:
            continue
        stop = ep - side * cfg.atr_mult * atr[[x for x in atr.index if x < d][-1]]
        hold = days[k: min(k + cfg.hold_days + 1, len(days))]
        out = None
        for x in hold:
            gg = by_day[x]
            gg = gg[(gg.index >= et) & (gg.index < pd.Timestamp(f'{x} {cfg.exit_time}'))]
            hit = gg[(gg.Low <= stop) if side > 0 else (gg.High >= stop)]
            if len(hit):
                o = float(hit.Open.iloc[0])
                out = (hit.index[0], min(stop, o) if side > 0 else max(stop, o), 'ATR stop'); break
            if x in rolls and x != d:
                xp, xt = fc.price_at(by_day[x], pd.Timestamp(f'{x} {cfg.exit_time}'))
                out = (xt, xp, 'expiry'); break
        if out is None:
            x = hold[-1]
            xp, xt = fc.price_at(by_day[x], pd.Timestamp(f'{x} {cfg.exit_time}'))
            out = (xt, xp, f'{cfg.hold_days}-session exit')
        trades.append(fc.trade_row(CHARGES, et, out[0], side, ep, out[1], out[2], fc.lot(d, cfg.lot_mode), fii_5d=round(w.sum())))
        free = out[0].date() + datetime.timedelta(days=1)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
