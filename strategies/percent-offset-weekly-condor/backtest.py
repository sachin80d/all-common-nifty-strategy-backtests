"""Weekly iron condor at ±2 %, 50 % target / 1.5× stop — NIFTY, the following week's contract.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (09:20) on each weekly expiry session (and the window's first session), on the next
            weekly when it is MIN_DTE..MAX_DTE (1-7) days away; one condor a week. Sell the put at the strike
            nearest spot × (1 − OTM_PCT 2 %) and the call nearest spot × (1 + 2 %); buy the put WING_PTS (150)
            below and the call 150 above. Skip if the net credit < MIN_CREDIT (0).
    Exits : TP_PCT (50) % of the credit captured (target) or a loss of SL_MULT (1.5) × the credit (stop) —
            pos_options.walk on 1-min bars; otherwise EXIT_TIME (15:15) on its expiry session.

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
import pos_options as po                      # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'weekly_iron_condor_pct_otm_tp_sl_credit_multiple'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    min_dte: int = int(os.environ.get('MIN_DTE', 1))
    max_dte: int = int(os.environ.get('MAX_DTE', 7))
    otm_pct: float = float(os.environ.get('OTM_PCT', 2.0))
    wing_pts: int = int(os.environ.get('WING_PTS', 150))
    min_credit: float = float(os.environ.get('MIN_CREDIT', 0.0))
    tp_pct: float = float(os.environ.get('TP_PCT', 50))
    sl_mult: float = float(os.environ.get('SL_MULT', 1.5))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    spot = fc.load('NIFTY')
    days = io.sessions(start, end + datetime.timedelta(days=10))
    trades, done = [], set()
    for k, d in enumerate([x for x in days if x <= end]):
        labs = io.lx()[d]
        if not (k == 0 or io.last_session(labs[0]) == d):
            continue
        lab = next((l for l in labs if cfg.min_dte <= (io.last_session(l) - d).days <= cfg.max_dte), None)
        if lab is None or lab in done:
            continue
        done.add(lab)
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        day = io.Day(d, label=lab)
        sp_ = spot[spot.index < ts]
        if not day.ok or sp_.empty:
            continue
        S = float(sp_.Close.iloc[-1])
        ps = min(day.strikes, key=lambda x: abs(x - S * (1 - cfg.otm_pct / 100)))
        cs = min(day.strikes, key=lambda x: abs(x - S * (1 + cfg.otm_pct / 100)))
        legs = {'SP': (day.sym(ps, 'PE'), -1), 'LP': (day.sym(ps - cfg.wing_pts, 'PE'), 1),
                'SC': (day.sym(cs, 'CE'), -1), 'LC': (day.sym(cs + cfg.wing_pts, 'CE'), 1)}
        entry = {n: day.at(s, ts) for n, (s, _) in legs.items()}
        if None in entry.values():
            print(f'  skipped {d}: a strike has no price'); continue
        credit = sum(-sg * entry[n] for n, (_, sg) in legs.items())
        if credit < cfg.min_credit or credit <= 0:
            continue
        xd = io.last_session(lab)
        r = po.walk(legs, entry, ts, pd.Timestamp(f'{xd} {cfg.exit_time}'), stop_value=credit * (1 + cfg.sl_mult),
                    target_value=credit * (1 - cfg.tp_pct / 100), stop_reason='credit stop', time_reason='expiry')
        if r is None:
            print(f'  skipped {d}: exit could not be priced'); continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum(-sg * (entry[n] - r['exit_px'][n]) for n, (_, sg) in legs.items()) * qty
        sell = sum(entry[n] if sg < 0 else r['exit_px'][n] for n, (_, sg) in legs.items()) * qty
        buy = sum(r['exit_px'][n] if sg < 0 else entry[n] for n, (_, sg) in legs.items()) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=8, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='short', exit_reason=r['reason'], expiry=xd, short_put=ps,
                           short_call=cs, qty=qty, orders=8, entry_px=round(credit, 2), exit_px=round(sum(-sg * r['exit_px'][n] for n, (_, sg) in legs.items()), 2),
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=65_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
