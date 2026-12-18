"""Intraday iron fly / condor with straddle-width wings, per-short-leg stop — NIFTY.

Rules (defaults in strategy.json):
    Entry : DAYS all (or 'expiry'), at ENTRY_TIME (09:35): S = ATM call + put of the nearest weekly. Sell the call at
            ATM + M_SHORT × S and the put at ATM − M_SHORT × S (0 = both ATM: an iron fly); buy the call wing at ATM +
            M_WING (1) × S and the put at ATM − S, snapped to listed strikes (a wing on / inside a short moves one
            strike out). 1 each.
    Stop  : each SHORT leg alone, LEG_SL_PCT (30) % above its sale (at the level or the worse open); wings and the
            other short ride on.
    Exit  : everything open at EXIT_TIME (15:15).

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
    name: str = 'intraday_iron_condor_straddle_width_wings'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:35')
    m_wing: float = float(os.environ.get('M_WING', 1.0))
    m_short: float = float(os.environ.get('M_SHORT', 0.0))
    leg_sl_pct: float = float(os.environ.get('LEG_SL_PCT', 30))
    days: str = os.environ.get('DAYS', 'all')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def snap(strikes, x):
    return min(strikes, key=lambda k: abs(k - x))


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok or (cfg.days == 'expiry' and day.dte != 0):
            continue
        t0, t_end = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        k = day.atm(t0)
        if k is None:
            continue
        S = sum(day.at(day.sym(k, c), t0) or 0 for c in ('CE', 'PE'))
        if S <= 0:
            continue
        sc, sp = snap(day.strikes, k + cfg.m_short * S), snap(day.strikes, k - cfg.m_short * S)
        wc, wp = snap(day.strikes, k + cfg.m_wing * S), snap(day.strikes, k - cfg.m_wing * S)
        if wc <= sc:
            wc = min([x for x in day.strikes if x > sc], default=sc + 50)
        if wp >= sp:
            wp = max([x for x in day.strikes if x < sp], default=sp - 50)
        legs = {'SC': (sc, 'CE', -1), 'SP': (sp, 'PE', -1), 'WC': (wc, 'CE', 1), 'WP': (wp, 'PE', 1)}
        e, x, why = {}, {}, []
        for n, (kk, t, sg) in legs.items():
            s = day.sym(kk, t)
            e[n] = day.at(s, t0)
            if e[n] is None:
                break
            b = day.bars(s)
            hit = io.short_leg_exit(b, e[n], t0, t_end, e[n] * (1 + cfg.leg_sl_pct / 100)) if sg < 0 else None
            if hit:
                x[n] = hit[0]; why.append('leg stop')
            else:
                x[n] = io.price_at_or_before(b, t_end) or e[n]
        if len(e) < 4 or None in e.values():
            continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum(-sg * (e[n] - x[n]) for n, (_, _, sg) in legs.items()) * qty
        sell = sum(e[n] if sg < 0 else x[n] for n, (_, _, sg) in legs.items()) * qty
        buy = sum(x[n] if sg < 0 else e[n] for n, (_, _, sg) in legs.items()) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=8, qty=qty)
        trades.append(dict(date=d, entry_time=t0, exit_time=t_end, side='short', exit_reason='leg stop + time' if why else 'time',
                           strikes=f'{wp}/{sp}/{sc}/{wc}', qty=qty, orders=8, entry_px=round(sum(-sg * e[n] for n, (_, _, sg) in legs.items()), 2),
                           exit_px=round(sum(-sg * x[n] for n, (_, _, sg) in legs.items()), 2), gross_pnl=round(gross, 2), slippage=slip,
                           brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=65_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
