"""Expiry-day morning-range iron condor — NIFTY weekly, expiry day.

Rules (defaults in strategy.json):
    Entry : on the weekly's expiry day at the end of the first RANGE_MINUTES (30): range = NIFTY spot's high / low
            so far. Only if the day opened inside the previous session's range and the weekly's put / call OI ratio
            then is PCR_MIN..PCR_MAX (0.7-1.4). Sell the call at the range high rounded to 50 + BUFFER_PTS (50) and
            the put at the range low rounded − 50; buy wings WING_PTS (100) beyond. 1 each.
    Target: TP_PCT (60) % of the credit captured (pos_options.walk). No stop. Exit: EXIT_TIME (14:30).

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
import pos_options as po                      # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'expiry_day_morning_range_iron_condor'
    range_minutes: int = int(os.environ.get('RANGE_MINUTES', 30))
    buffer_pts: float = float(os.environ.get('BUFFER_PTS', 50))
    wing_pts: int = int(os.environ.get('WING_PTS', 100))
    pcr_min: float = float(os.environ.get('PCR_MIN', 0.7))
    pcr_max: float = float(os.environ.get('PCR_MAX', 1.4))
    tp_pct: float = float(os.environ.get('TP_PCT', 60))
    exit_time: str = os.environ.get('EXIT_TIME', '14:30')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    spot = fc.load('NIFTY')
    dd = ta.daily(spot)
    dd.index = dd.index.date
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok or day.dte != 0 or 'OI' not in day.ch:
            continue
        ts = pd.Timestamp(f'{d} 09:15') + pd.Timedelta(minutes=cfg.range_minutes)
        s = spot[(spot.index.date == d) & (spot.index < ts)]
        prev = dd[dd.index < d]
        if s.empty or prev.empty:
            continue
        if not prev.Low.iloc[-1] <= s.Open.iloc[0] <= prev.High.iloc[-1]:
            continue
        oi = day.ch[day.ch.index < ts]
        oi = oi[oi.index == oi.index.max()]
        ce, pe = oi[oi.symbol.str.endswith('CE')].OI.sum(), oi[oi.symbol.str.endswith('PE')].OI.sum()
        if not ce or not cfg.pcr_min <= pe / ce <= cfg.pcr_max:
            continue
        sc = round(s.High.max() / 50) * 50 + cfg.buffer_pts
        sp = round(s.Low.min() / 50) * 50 - cfg.buffer_pts
        legs = {'SC': (day.sym(sc, 'CE'), -1), 'LC': (day.sym(sc + cfg.wing_pts, 'CE'), 1),
                'SP': (day.sym(sp, 'PE'), -1), 'LP': (day.sym(sp - cfg.wing_pts, 'PE'), 1)}
        entry = {n: day.at(sy, ts) for n, (sy, _) in legs.items()}
        if None in entry.values():
            continue
        credit = sum(-sg * entry[n] for n, (_, sg) in legs.items())
        if credit <= 0:
            continue
        r = po.walk(legs, entry, ts, pd.Timestamp(f'{d} {cfg.exit_time}'), target_value=credit * (1 - cfg.tp_pct / 100))
        if r is None:
            continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum(-sg * (entry[n] - r['exit_px'][n]) for n, (_, sg) in legs.items()) * qty
        sell = sum(entry[n] if sg < 0 else r['exit_px'][n] for n, (_, sg) in legs.items()) * qty
        buy = sum(r['exit_px'][n] if sg < 0 else entry[n] for n, (_, sg) in legs.items()) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=8, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='short', exit_reason=r['reason'], short_call=sc, short_put=sp,
                           qty=qty, orders=8, entry_px=round(credit, 2), exit_px=round(sum(-sg * r['exit_px'][n] for n, (_, sg) in legs.items()), 2),
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=65_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
