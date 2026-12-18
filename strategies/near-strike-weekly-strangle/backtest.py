"""Intraday short strangle at ATM ± N strikes (optionally inverted / winged), 50% leg stops — NIFTY weekly options.

Rules (defaults in strategy.json; STRIKE_MODE distance): at ENTRY_TIME (09:20), nearest weekly, ATM = strike nearest
the parity forward. Sell the call DISTANCE_STRIKES (1) strike above ATM and the put the same below (INVERTED swaps them: call at the lower
strike, put at the higher); WING_STRIKES > 0 also buys a call / put that many strikes further out. Each sold leg stops on its own at
LEG_SL_PCT (50) % above entry (the level or the worse open); wings stay on. Everything left closes at EXIT_TIME (15:15).
STRIKE_MODE delta is not implemented (default is distance).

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
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)

import intra_options as io                    # noqa: E402


@dataclass
class Config:
    name: str = 'short_strangle_delta_or_distance_inverted'
    strike_mode: str = os.environ.get('STRIKE_MODE', 'distance')
    distance_strikes: int = int(os.environ.get('DISTANCE_STRIKES', 1))
    inverted: bool = os.environ.get('INVERTED', '0') == '1'
    wing_strikes: int = int(os.environ.get('WING_STRIKES', 0))
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    leg_sl_pct: float = float(os.environ.get('LEG_SL_PCT', 50))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    assert cfg.strike_mode == 'distance', 'only STRIKE_MODE=distance is implemented'
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok:
            continue
        t, t_end = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        k = day.atm(t)
        if k is None:
            continue
        i = day.strikes.index(k)
        n = cfg.distance_strikes
        if i - n - cfg.wing_strikes < 0 or i + n + cfg.wing_strikes >= len(day.strikes):
            continue
        kc, kp = day.strikes[i + n], day.strikes[i - n]
        if cfg.inverted:
            kc, kp = kp, kc
        legs = [(day.sym(kc, 'CE'), -1), (day.sym(kp, 'PE'), -1)]
        if cfg.wing_strikes:
            legs += [(day.sym(day.strikes[day.strikes.index(kc) + cfg.wing_strikes], 'CE'), 1),
                     (day.sym(day.strikes[day.strikes.index(kp) - cfg.wing_strikes], 'PE'), 1)]
        rows, ok = [], True
        for s, sgn in legs:
            bb = day.bars(s)
            e = day.at(s, t)
            if not e:
                ok = False; break
            hit = io.short_leg_exit(bb, e, t, t_end, e * (1 + cfg.leg_sl_pct / 100)) if sgn < 0 else None
            x = (hit[0], hit[1], 'leg stop') if hit else (io.price_at_or_before(bb, t_end), t_end, 'time')
            if x[0] is None:
                ok = False; break
            rows.append((sgn, e) + x)
        if not ok:
            continue
        qty = fc.lot(d, cfg.lot_mode)
        sell = sum(e for sgn, e, *_ in rows if sgn < 0) + sum(x for sgn, e, x, *_ in rows if sgn > 0)
        buy = sum(x for sgn, e, x, *_ in rows if sgn < 0) + sum(e for sgn, e, *_ in rows if sgn > 0)
        gross = (sell - buy) * qty
        o = 2 * len(rows)
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell * qty, buy=buy * qty, orders=o, qty=qty)
        nstop = sum(r[4] == 'leg stop' for r in rows)
        trades.append(dict(date=d, entry_time=t, exit_time=max(r[3] for r in rows), side='short',
                           exit_reason=f'leg stop {cfg.leg_sl_pct:g}%' if nstop else 'time', call_strike=kc, put_strike=kp, qty=qty, orders=o,
                           entry_px=round(sum(-sgn * e for sgn, e, *_ in rows), 2), exit_px=round(sum(-sgn * x for sgn, e, x, *_ in rows), 2),
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=65_000 if cfg.wing_strikes else 140_000))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
