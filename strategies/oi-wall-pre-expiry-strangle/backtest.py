"""Session before the weekly expiry: short strangle at the max call-OI strike and one strike below the max put-OI strike, 2x stop —
NIFTY weekly options, held to the expiry close.

Rules (defaults in strategy.json): on the session whose next session is the nearest weekly's last one, at
ENTRY_TIME (15:00), from that expiry's OI on the bar ending 15:00: resistance = the call strike with the most OI, support = the put strike
with the most OI. Sell the call at resistance and the put SUPPORT_STEPS (1) strike interval below support (nearest listed at or below),
1 lot each; skipped unless the call is above and the put below the parity forward. Stop: the pair costs SL_MULT (2) × the credit (each
minute's open value, pos_options.walk on_opens). Exit: the expiry session's last print.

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
import pos_options as po                      # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'pre_expiry_strangle_beyond_support_resistance_2x_sl'
    entry_time: str = os.environ.get('ENTRY_TIME', '15:00')
    support_steps: int = int(os.environ.get('SUPPORT_STEPS', 1))
    sl_mult: float = float(os.environ.get('SL_MULT', 2.0))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    sess = io.sessions(start, end + datetime.timedelta(days=10))
    trades = []
    for k, d in enumerate(sess[:-1]):
        if d > end:
            break
        day = io.Day(d)
        if not day.ok or day.expiry != sess[k + 1] or 'OI' not in day.ch:
            continue
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        at = day.ch[day.ch.index == ts - pd.Timedelta(minutes=1)]
        F = day.fwd(ts)
        if at.empty or F is None:
            continue
        ce, pe = at[at.symbol.str.endswith('CE')], at[at.symbol.str.endswith('PE')]
        if ce.empty or pe.empty:
            continue
        res = int(ce.symbol.iloc[int(np.argmax(ce.OI.values))][len(day.p):-2])
        sup = int(pe.symbol.iloc[int(np.argmax(pe.OI.values))][len(day.p):-2])
        gap = min(np.diff(day.strikes)) if len(day.strikes) > 1 else 50
        kp = max((x for x in day.strikes if x <= sup - cfg.support_steps * gap), default=None)
        if kp is None or not (res > F and kp < F):
            continue
        legs = {'C': (day.sym(res, 'CE'), -1), 'P': (day.sym(kp, 'PE'), -1)}
        ent = {k_: day.at(s, ts) for k_, (s, _) in legs.items()}
        if any(not v for v in ent.values()):
            continue
        C = sum(ent.values())
        r = po.walk(legs, ent, ts, pd.Timestamp(f'{day.expiry} 15:29'), stop_value=cfg.sl_mult * C, stop_reason=f'{cfg.sl_mult:g}x credit',
                    time_reason='expiry', on_opens=True)
        if r is None:
            continue
        X = sum(r['exit_px'].values())
        qty = fc.lot(d, cfg.lot_mode)
        gross = (C - X) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=C * qty, buy=X * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='short', exit_reason=r['reason'], call=res, put=kp, qty=qty,
                           orders=4, entry_px=round(C, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                           taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
