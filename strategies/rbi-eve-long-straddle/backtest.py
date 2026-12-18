"""RBI policy pre-event straddle — NIFTY: buy the ATM call and put at 15:15 the session before an MPC decision.

Rules (defaults in strategy.json): at ENTRY_TIME (15:15) on the session before an RBI MPC decision date, buy the
call and put of the nearest expiry that expires AFTER the decision day (STRANGLE_WIDTH_PCT 0 = both ATM), 1 each; no stop; exit at
EXIT_TIME (11:30) on the decision day. EVENT_DATES lists only Oct 2025 onward, so the earlier decision dates (RBI's published MPC
schedule) are added for the 5-year run.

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
EARLIER = ('2021-10-08,2021-12-08,2022-02-10,2022-04-08,2022-05-04,2022-06-08,2022-08-05,2022-09-30,2022-12-07,2023-02-08,'
           '2023-04-06,2023-06-08,2023-08-10,2023-10-06,2023-12-08,2024-02-08,2024-04-05,2024-06-07,2024-08-08,2024-10-09,'
           '2024-12-06,2025-02-07,2025-04-09,2025-06-06,2025-08-06')


@dataclass
class Config:
    name: str = 'rbi_policy_pre_event_strangle'
    event_dates: str = os.environ.get('EVENT_DATES', '2025-10-01,2025-12-05,2026-02-06,2026-04-08,2026-06-05,2026-08-05,2026-10-07,2026-12-04,2027-02-05')
    entry_time: str = os.environ.get('ENTRY_TIME', '15:15')
    exit_time: str = os.environ.get('EXIT_TIME', '11:30')
    strangle_width_pct: float = float(os.environ.get('STRANGLE_WIDTH_PCT', 0.0))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    events = sorted({datetime.date.fromisoformat(x) for x in (EARLIER + ',' + cfg.event_dates).split(',')})
    days = io.sessions(start - datetime.timedelta(days=7), end)
    trades = []
    for ev in events:
        if not start <= ev <= end or ev not in days:
            continue
        d = days[days.index(ev) - 1]
        labs = [l for l in io.lx()[d] if io.last_session(l) > ev]
        if not labs:
            continue
        day, nd = io.Day(d, label=labs[0]), io.Day(ev, label=labs[0])
        ts, tx = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{ev} {cfg.exit_time}')
        F = day.fwd(ts) if day.ok else None
        if F is None or not nd.ok:
            continue
        kc = min(day.strikes, key=lambda x: abs(x - F * (1 + cfg.strangle_width_pct / 100)))
        kp = min(day.strikes, key=lambda x: abs(x - F * (1 - cfg.strangle_width_pct / 100)))
        s = {'CE': day.sym(kc, 'CE'), 'PE': day.sym(kp, 'PE')}
        e = {c: day.at(s[c], ts) for c in s}
        x = {c: io.price_at_or_before(nd.bars(s[c]), tx) for c in s}
        if None in e.values() or None in x.values():
            continue
        qty = fc.lot(d, cfg.lot_mode)
        D, X = sum(e.values()), sum(x.values())
        gross = (X - D) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=X * qty, buy=D * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=tx, side='long', exit_reason='after RBI 11:30', event=ev, qty=qty, orders=4,
                           entry_px=round(D, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=round(D * qty)))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
