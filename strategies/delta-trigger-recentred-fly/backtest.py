"""ATM short straddle with 0.1-delta wings, re-centred whenever a short leg's |delta| passes 0.65 — NIFTY weekly options, intraday.

Rules (defaults in strategy.json): at ENTRY_TIME (09:20) sell the ATM call and put (strike nearest the parity
forward) of the nearest weekly and buy the call and put nearest 0.1 |delta| (WING_DELTA; Black-76 on the forward, closes of the bar ending
at that minute), 1 lot each. Every CHECK_MIN (1) minute each short's |delta| (from the bar that just closed) is read; above
DELTA_THRESHOLD (0.65) → everything closes at that minute's open and a fresh structure opens around the new ATM — at most MAX_ADJUSTMENTS
(3) a session, none after LAST_RECENTRE (14:45) (later breaches are ignored). No stop. EXIT_TIME 15:15. Each structure is one trade row.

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
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)

from greeks import b76_delta, years_to        # noqa: E402


@dataclass
class Config:
    name: str = 'delta_breach_recentred_straddle_with_wings'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    wing_delta: float = float(os.environ.get('WING_DELTA', 0.1))
    delta_threshold: float = float(os.environ.get('DELTA_THRESHOLD', 0.65))
    max_adjustments: int = int(os.environ.get('MAX_ADJUSTMENTS', 3))
    check_min: int = int(os.environ.get('CHECK_MIN', 1))
    last_recentre: str = os.environ.get('LAST_RECENTRE', '14:45')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def wing(day, t, F, typ, target):
    tb = t - pd.Timedelta(minutes=1)
    if tb not in day.close.index:
        return None
    row = day.close.loc[tb]
    T = years_to(t, day.expiry)
    best = None
    for k in day.strikes:
        if (typ == 'CE' and k <= F) or (typ == 'PE' and k >= F):
            continue
        px = row.get(day.sym(k, typ), np.nan)
        if np.isfinite(px):
            dl = b76_delta(F, k, T, px, typ)
            if np.isfinite(dl) and (best is None or abs(abs(dl) - target) < best[0]):
                best = (abs(abs(dl) - target), k)
    return best[1] if best else None


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok:
            continue
        t, t_end, t_last = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{d} {cfg.exit_time}'), pd.Timestamp(f'{d} {cfg.last_recentre}')
        fs = day.fwd_series()
        n = 0
        while t < t_end:
            F = day.fwd(t)
            K = day.atm(t)
            if F is None or K is None:
                break
            wc, wp = wing(day, t, F, 'CE', cfg.wing_delta), wing(day, t, F, 'PE', cfg.wing_delta)
            if wc is None or wp is None:
                break
            legs = {'SC': (day.sym(K, 'CE'), -1), 'SP': (day.sym(K, 'PE'), -1), 'LC': (day.sym(wc, 'CE'), 1), 'LP': (day.sym(wp, 'PE'), 1)}
            ent = {k: day.at(s, t) for k, (s, _) in legs.items()}
            if any(not v for v in ent.values()):
                break
            xt, why = t_end, 'time'
            if n < cfg.max_adjustments:
                cl = day.close[[legs['SC'][0], legs['SP'][0]]].ffill()
                for tb in cl.index[(cl.index >= t) & (cl.index < min(t_last, t_end) - pd.Timedelta(minutes=1))]:
                    tt = tb + pd.Timedelta(minutes=1)
                    if (tt.minute % cfg.check_min) or not np.isfinite(fs.get(tb, np.nan)):
                        continue
                    T = years_to(tt, day.expiry)
                    dc = b76_delta(fs[tb], K, T, cl.at[tb, legs['SC'][0]], 'CE')
                    dp = b76_delta(fs[tb], K, T, cl.at[tb, legs['SP'][0]], 'PE')
                    if (np.isfinite(dc) and abs(dc) > cfg.delta_threshold) or (np.isfinite(dp) and abs(dp) > cfg.delta_threshold):
                        xt, why = tt, 'delta breach'; break
            xp = {k: (day.at(s, xt) if why != 'time' else None) for k, (s, _) in legs.items()}
            xp = {k: (v if v is not None else io.price_at_or_before(day.bars(legs[k][0]), xt)) for k, v in xp.items()}
            if any(v is None for v in xp.values()):
                break
            qty = fc.lot(d, cfg.lot_mode)
            gross = sum(sgn * (xp[k] - ent[k]) for k, (_, sgn) in legs.items()) * qty
            sell = (ent['SC'] + ent['SP'] + xp['LC'] + xp['LP']) * qty
            buy = (xp['SC'] + xp['SP'] + ent['LC'] + ent['LP']) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=8, qty=qty)
            trades.append(dict(date=d, entry_time=t, exit_time=xt, side='short', exit_reason=why, strike=K, wings=f'{wc}/{wp}', qty=qty, orders=8,
                               entry_px=round(ent['SC'] + ent['SP'] - ent['LC'] - ent['LP'], 2),
                               exit_px=round(xp['SC'] + xp['SP'] - xp['LC'] - xp['LP'], 2), gross_pnl=round(gross, 2), slippage=slip,
                               brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=65_000))
            if why == 'time':
                break
            n += 1
            t = xt
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
