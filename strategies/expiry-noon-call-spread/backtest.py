"""Expiry-day midday OTM call credit spread — NIFTY weekly expiry day.

Rules (defaults in strategy.json): on the weekly's expiry day at ENTRY_TIME (11:00), sell the call nearest spot +
OTM_PTS (175) and buy the call WIDTH_PTS (50) above (SIDE call; 'put' / 'both' / 'trend' variants), 1 each; target: TARGET_PCT (50) %
of the credit kept (pos_options.walk); STOP_X_CREDIT 0 = none; exit EXIT_AFTER_MIN (60) minutes after entry or EXIT_TIME (13:30).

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
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'expiry_day_midday_otm_call_credit_spread'
    entry_time: str = os.environ.get('ENTRY_TIME', '11:00')
    otm_pts: float = float(os.environ.get('OTM_PTS', 175))
    width_pts: float = float(os.environ.get('WIDTH_PTS', 50))
    side: str = os.environ.get('SIDE', 'call')
    target_pct: float = float(os.environ.get('TARGET_PCT', 50))
    exit_after_min: int = int(os.environ.get('EXIT_AFTER_MIN', 60))
    exit_time: str = os.environ.get('EXIT_TIME', '13:30')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    spot = fc.load('NIFTY')
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok or day.dte != 0:
            continue
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        sp = spot[(spot.index.date == d)]
        s0 = sp[sp.index < ts]
        if s0.empty:
            continue
        S = float(s0.Close.iloc[-1])
        sides = [cfg.side] if cfg.side in ('call', 'put') else ['call', 'put'] if cfg.side == 'both' else \
            ['call' if S < float(sp.Open.iloc[0]) else 'put']
        legs = {}
        for sd in sides:
            if sd == 'call':
                k = min(day.strikes, key=lambda x: abs(x - (S + cfg.otm_pts)))
                legs.update({'SC': (day.sym(k, 'CE'), -1), 'LC': (day.sym(k + cfg.width_pts, 'CE'), 1)})
            else:
                k = min(day.strikes, key=lambda x: abs(x - (S - cfg.otm_pts)))
                legs.update({'SP': (day.sym(k, 'PE'), -1), 'LP': (day.sym(k - cfg.width_pts, 'PE'), 1)})
        entry = {n: day.at(s, ts) for n, (s, _) in legs.items()}
        if None in entry.values():
            continue
        credit = sum(-sg * entry[n] for n, (_, sg) in legs.items())
        if credit <= 0:
            continue
        t_end = min(ts + pd.Timedelta(minutes=cfg.exit_after_min), pd.Timestamp(f'{d} {cfg.exit_time}'))
        r = po.walk(legs, entry, ts, t_end, target_value=credit * (1 - cfg.target_pct / 100), target_reason='50% of credit')
        if r is None:
            continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum(-sg * (entry[n] - r['exit_px'][n]) for n, (_, sg) in legs.items()) * qty
        sell = sum(entry[n] if sg < 0 else r['exit_px'][n] for n, (_, sg) in legs.items()) * qty
        buy = sum(r['exit_px'][n] if sg < 0 else entry[n] for n, (_, sg) in legs.items()) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=2 * len(legs), qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='short', exit_reason=r['reason'], qty=qty, orders=2 * len(legs),
                           entry_px=round(credit, 2), exit_px=round(sum(-sg * r['exit_px'][n] for n, (_, sg) in legs.items()), 2),
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=40_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
