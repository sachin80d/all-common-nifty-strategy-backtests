"""Overnight iron condor 15:15 → 15:15, shorts 4 strikes out, wings 6 — NIFTY.

Rules (defaults in strategy.json):
    Entry : every session at ENTRY_TIME (15:15), nearest weekly NOT expiring that day: sell the call SHORT_OFFSET (4) strikes above
            ATM and the put 4 below, buy the call WING_OFFSET (6) above and the put 6 below (USE_POINTS off). 1 each.
            SKIP_PRE_EXPIRY: no entry on the session before that weekly's expiry. One condor overnight at a time.
    Exit  : EXIT_TIME (15:15) the next session. No stop.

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
import intra_options as io                    # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'btst_overnight_iron_condor_4_6_strikes_1515_to_1515'
    entry_time: str = os.environ.get('ENTRY_TIME', '15:15')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    short_offset: int = int(os.environ.get('SHORT_OFFSET', 4))
    wing_offset: int = int(os.environ.get('WING_OFFSET', 6))
    skip_pre_expiry: bool = os.environ.get('SKIP_PRE_EXPIRY', '1') != '0'
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    days = io.sessions(start, end + datetime.timedelta(days=7))
    trades = []
    for d, n in zip(days, days[1:]):
        if d > end:
            break
        day = io.Day(d, min_dte=1)
        if not day.ok or (cfg.skip_pre_expiry and day.expiry == n):
            continue
        ts, tx = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{n} {cfg.exit_time}')
        k = day.atm(ts)
        if k is None:
            continue
        lad = day.strikes
        i = lad.index(k)
        if i - cfg.wing_offset < 0 or i + cfg.wing_offset >= len(lad):
            continue
        legs = {'SC': (lad[i + cfg.short_offset], 'CE', -1), 'LC': (lad[i + cfg.wing_offset], 'CE', 1),
                'SP': (lad[i - cfg.short_offset], 'PE', -1), 'LP': (lad[i - cfg.wing_offset], 'PE', 1)}
        nd = io.Day(n, label=day.label)
        e = {nm: day.at(day.sym(kk, t), ts) for nm, (kk, t, _) in legs.items()}
        x = {nm: (io.price_at_or_before(nd.bars(nd.sym(kk, t)), tx) if nd.ok else None) for nm, (kk, t, _) in legs.items()}
        if None in e.values() or None in x.values():
            continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum(-sg * (e[nm] - x[nm]) for nm, (_, _, sg) in legs.items()) * qty
        sell = sum(e[nm] if sg < 0 else x[nm] for nm, (_, _, sg) in legs.items()) * qty
        buy = sum(x[nm] if sg < 0 else e[nm] for nm, (_, _, sg) in legs.items()) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=8, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=tx, side='short', exit_reason='next-day 15:15', qty=qty, orders=8,
                           entry_px=round(sum(-sg * e[nm] for nm, (_, _, sg) in legs.items()), 2),
                           exit_px=round(sum(-sg * x[nm] for nm, (_, _, sg) in legs.items()), 2), gross_pnl=round(gross, 2), slippage=slip,
                           brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=65_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
