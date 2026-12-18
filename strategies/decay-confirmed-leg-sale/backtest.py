"""Wait-and-trade short straddle (sell each leg after it decays 10 %) — NIFTY intraday.

Rules (defaults in strategy.json):
    Reference: at REFERENCE_TIME (09:20) the ATM strike of the nearest weekly (fixed for the day) and its call's and
            put's prices.
    Entry : each leg on its own — sell it at the first trade, before LAST_ENTRY (14:30), WT_VALUE (10) WT_UNIT (pct)
            below its reference (DIRECTION down; 'up' = above). At the level, or the minute's open past it.
    Stop  : each leg LEG_SL_PCT (25) % above its own entry (at the level, or the worse open).
    Re-entry: MAX_REENTRIES (0). Exit: EXIT_TIME 15:15.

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
    name: str = 'wait_and_trade_momentum_short_straddle'
    reference_time: str = os.environ.get('REFERENCE_TIME', '09:20')
    direction: str = os.environ.get('DIRECTION', 'down')
    wt_value: float = float(os.environ.get('WT_VALUE', 10))
    wt_unit: str = os.environ.get('WT_UNIT', 'pct')
    leg_sl_pct: float = float(os.environ.get('LEG_SL_PCT', 25))
    last_entry: str = os.environ.get('LAST_ENTRY', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        t0, t_last, t_end = (pd.Timestamp(f'{d} {x}') for x in (cfg.reference_time, cfg.last_entry, cfg.exit_time))
        k = day.atm(t0) if day.ok else None
        if k is None:
            continue
        qty = fc.lot(d, cfg.lot_mode)
        for typ in ('CE', 'PE'):
            s = day.sym(k, typ)
            ref = day.at(s, t0)
            if ref is None:
                continue
            delta = ref * cfg.wt_value / 100 if cfg.wt_unit == 'pct' else cfg.wt_value
            lvl = ref - delta if cfg.direction == 'down' else ref + delta
            b = day.bars(s)
            w = b[(b.index > t0) & (b.index <= t_last)]
            hit = w[w.Low <= lvl] if cfg.direction == 'down' else w[w.High >= lvl]
            if hit.empty:
                continue
            o = float(hit.Open.iloc[0])
            et, e = hit.index[0], (min(lvl, o) if cfg.direction == 'down' else max(lvl, o))
            st = io.short_leg_exit(b, e, et + pd.Timedelta(minutes=1), t_end, e * (1 + cfg.leg_sl_pct / 100))
            xp, xt, why = (st[0], st[1], 'stop') if st else (io.price_at_or_before(b, t_end), t_end, 'time')
            gross = (e - xp) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=e * qty, buy=xp * qty, orders=2, qty=qty)
            trades.append(dict(date=d, entry_time=et, exit_time=xt, side='short', exit_reason=why, symbol=s, qty=qty, orders=2,
                               entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                               taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=70_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
