"""Event-eve short iron fly into an RBI policy or Budget announcement (IV crush) — NIFTY options, positional.

Rules (defaults in strategy.json): events = RBI_DATES (MPC decisions; the source lists Feb-2024 onward — the 2021-10..
2023-12 decision dates from RBI's published MPC calendar are added, as in rbi-eve-long-straddle) and BUDGET_DATES (plus 2022-02-01,
2023-02-01). ENTRY_MINUTES_BEFORE_CLOSE (5) before the close (15:25) of the session before the event day: sell the ATM call and put
(strike nearest the parity forward) of the nearest expiry that expires AFTER the event day and buy the call WING_WIDTH_PCT (3) % above and
the put 3 % below the forward (an iron fly), 1 lot each. Stop: down STOP_PCT (50) % of the net credit (each minute's open value — an
overnight gap is charged in full). Exit: RBI_EXIT_TIME (10:45) on an RBI day, BUDGET_EXIT_TIME (15:15) on a Budget day. Expiries the lake
does not store on the entry day are skipped (printed).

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
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)

RBI_PRE = '2021-10-08,2021-12-08,2022-02-10,2022-04-08,2022-05-04,2022-06-08,2022-08-05,2022-09-30,2022-12-07,2023-02-08,2023-04-06,2023-06-08,2023-08-10,2023-10-06,2023-12-08'


@dataclass
class Config:
    name: str = 'event_eve_short_straddle_iv_crush'
    rbi_dates: str = os.environ.get('RBI_DATES', RBI_PRE + ',2024-02-08,2024-04-05,2024-06-07,2024-08-08,2024-10-09,2024-12-06,2025-02-07,2025-04-09,'
                                    '2025-06-06,2025-08-06,2025-10-01,2025-12-05,2026-02-06,2026-04-08,2026-06-05,2026-08-05,2026-10-07')
    budget_dates: str = os.environ.get('BUDGET_DATES', '2022-02-01,2023-02-01,2024-02-01,2024-07-23,2025-02-01,2026-02-01')
    entry_minutes_before_close: int = int(os.environ.get('ENTRY_MINUTES_BEFORE_CLOSE', 5))
    rbi_exit_time: str = os.environ.get('RBI_EXIT_TIME', '10:45')
    budget_exit_time: str = os.environ.get('BUDGET_EXIT_TIME', '15:15')
    wing_width_pct: float = float(os.environ.get('WING_WIDTH_PCT', 3.0))
    stop_pct: float = float(os.environ.get('STOP_PCT', 50))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    sess = io.sessions(start - datetime.timedelta(days=7), end + datetime.timedelta(days=7))
    ev = [(datetime.date.fromisoformat(x), 'RBI') for x in cfg.rbi_dates.split(',') if x] +          [(datetime.date.fromisoformat(x), 'Budget') for x in cfg.budget_dates.split(',') if x]
    trades = []
    for e, kind in sorted(ev):
        es = next((x for x in sess if x >= e), None)
        if es is None or sess.index(es) == 0:
            continue
        d = sess[sess.index(es) - 1]
        if not (start <= d <= end):
            continue
        lab = next((l for l in io.lx().get(d, []) if (io.last_session(l) or l) > es), None)
        day = io.Day(d, label=lab) if lab else None
        if day is None or not day.ok:
            print(f'  skipped {kind} {e}: no stored expiry after the event on {d}'); continue
        ts = pd.Timestamp(f'{d} 15:30') - pd.Timedelta(minutes=cfg.entry_minutes_before_close)
        F, K = day.fwd(ts), day.atm(ts)
        if F is None or K is None:
            continue
        legs = {'SC': (day.sym(K, 'CE'), -1), 'SP': (day.sym(K, 'PE'), -1)}
        if cfg.wing_width_pct > 0:
            legs['LC'] = (day.sym(min(day.strikes, key=lambda x: abs(x - F * (1 + cfg.wing_width_pct / 100))), 'CE'), 1)
            legs['LP'] = (day.sym(min(day.strikes, key=lambda x: abs(x - F * (1 - cfg.wing_width_pct / 100))), 'PE'), 1)
        ent = {k: day.at(s, ts) for k, (s, _) in legs.items()}
        if any(not v for v in ent.values()):
            continue
        cr = sum(-sg * ent[k] for k, (_, sg) in legs.items())
        t_end = pd.Timestamp(f"{es} {cfg.rbi_exit_time if kind == 'RBI' else cfg.budget_exit_time}")
        r = po.walk(legs, ent, ts, t_end, stop_value=cr * (1 + cfg.stop_pct / 100), time_reason=f'after {kind}', on_opens=True)
        if r is None:
            print(f'  skipped {kind} {e}: exit not priced'); continue
        x = r['exit_px']
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum(sg * (x[k] - ent[k]) for k, (_, sg) in legs.items()) * qty
        sell = sum((ent[k] if sg < 0 else x[k]) for k, (_, sg) in legs.items()) * qty
        buy = sum((x[k] if sg < 0 else ent[k]) for k, (_, sg) in legs.items()) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=2 * len(legs), qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='short', exit_reason=r['reason'], event=f'{kind} {e}', strike=K,
                           qty=qty, orders=2 * len(legs), entry_px=round(cr, 2), exit_px=round(sum(-sg * x[k] for k, (_, sg) in legs.items()), 2),
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2),
                           margin=65_000))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
