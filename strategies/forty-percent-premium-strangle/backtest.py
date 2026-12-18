"""Short strangle at 40 % of the ATM premium, 1.75× leg stops — NIFTY intraday.

Rules (defaults in strategy.json): at ENTRY_TIME (10:00), nearest weekly, per side sell the OTM option whose price is
closest to PREMIUM_RATIO (0.4) × that side's ATM premium, 1 each; each leg stops at LEG_SL_MULT (1.75) × its entry (at the level or the
worse open), the other runs on; EXIT_TIME 15:15. One trade row per day.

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
    name: str = 'short_strangle_40pct_atm_premium_strikes_175x_leg_sl'
    entry_time: str = os.environ.get('ENTRY_TIME', '10:00')
    premium_ratio: float = float(os.environ.get('PREMIUM_RATIO', 0.4))
    leg_sl_mult: float = float(os.environ.get('LEG_SL_MULT', 1.75))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        t0, t_end = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        k = day.atm(t0) if day.ok else None
        if k is None or t0 not in day.open.index:
            continue
        row = day.open.loc[t0]
        legs = {}
        for typ in ('CE', 'PE'):
            a = day.at(day.sym(k, typ), t0)
            c = [(int(s[len(day.p):-2]), p) for s, p in row.items() if s.endswith(typ) and p == p and p > 0]
            c = [(kk, p) for kk, p in c if (kk > k if typ == 'CE' else kk < k)]
            if a is None or not c:
                break
            kk, p = min(c, key=lambda x: abs(x[1] - cfg.premium_ratio * a))
            legs[typ] = (day.sym(kk, typ), p)
        if len(legs) < 2:
            continue
        x, why = {}, 'time'
        for typ, (s, e) in legs.items():
            h = io.short_leg_exit(day.bars(s), e, t0, t_end, e * cfg.leg_sl_mult)
            if h:
                x[typ], why = h[0], f'leg stop {cfg.leg_sl_mult:g}x'
            else:
                x[typ] = io.price_at_or_before(day.bars(s), t_end) or e
        qty = fc.lot(d, cfg.lot_mode)
        C, X = sum(e for _, e in legs.values()), sum(x.values())
        gross = (C - X) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=C * qty, buy=X * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=t0, exit_time=t_end, side='short', exit_reason=why, qty=qty, orders=4, entry_px=round(C, 2),
                           exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
