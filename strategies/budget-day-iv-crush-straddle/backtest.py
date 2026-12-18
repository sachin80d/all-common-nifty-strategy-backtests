"""Union Budget day intraday short ATM straddle with 20% per-leg stops — NIFTY weekly options.

Rules (defaults in strategy.json; ENTRY_MODE fixed, SL_MODE per_leg): only on BUDGET_DATES (the source's list
2024-02-01, 2024-07-23, 2025-02-01, 2026-02-01, plus 2022-02-01 and 2023-02-01 so the 5-year window has its Budgets; 2024-02-01 was
the interim Budget). At ENTRY_TIME (10:15) sell the ATM call and put (strike nearest the parity forward) of the nearest weekly, 1 lot
each. Each leg is bought back when it trades LEG_SL_PCT (20) % above its sale price (the level, or the worse open); the other rides on.
EXIT_TIME 15:25. The wait and combined variants are not implemented.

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


@dataclass
class Config:
    name: str = 'budget_day_intraday_short_straddle_leg_sl'
    budget_dates: str = os.environ.get('BUDGET_DATES', '2022-02-01,2023-02-01,2024-02-01,2024-07-23,2025-02-01,2026-02-01')
    entry_mode: str = os.environ.get('ENTRY_MODE', 'fixed')
    entry_time: str = os.environ.get('ENTRY_TIME', '10:15')
    sl_mode: str = os.environ.get('SL_MODE', 'per_leg')
    leg_sl_pct: float = float(os.environ.get('LEG_SL_PCT', 20))
    exit_time: str = os.environ.get('EXIT_TIME', '15:25')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    assert cfg.entry_mode == 'fixed' and cfg.sl_mode == 'per_leg'
    dates = sorted(datetime.date.fromisoformat(x) for x in cfg.budget_dates.split(',') if x)
    trades = []
    for d in [x for x in dates if start <= x <= end]:
        day = io.Day(d)
        if not day.ok:
            print(f'  skipped {d}: no session / chain'); continue
        t, t_end = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        k = day.atm(t)
        legs = []
        for typ in ('CE', 'PE'):
            s = day.sym(k, typ)
            bb, e = day.bars(s), day.at(s, t)
            hit = io.short_leg_exit(bb, e, t, t_end, e * (1 + cfg.leg_sl_pct / 100))
            legs.append((e,) + ((hit[0], hit[1], 'leg stop') if hit else (io.price_at_or_before(bb, t_end), t_end, 'time')))
        E, X = sum(x[0] for x in legs), sum(x[1] for x in legs)
        qty = fc.lot(d, cfg.lot_mode)
        gross = (E - X) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=E * qty, buy=X * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=t, exit_time=max(x[2] for x in legs), side='short',
                           exit_reason='leg stop' if any(x[3] == 'leg stop' for x in legs) else 'time', strike=k, qty=qty, orders=4,
                           entry_px=round(E, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                           taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
