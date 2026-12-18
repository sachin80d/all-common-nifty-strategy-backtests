"""Long ATM straddle overnight into a US CPI release / FOMC decision night — NIFTY weekly options.

Rules (defaults in strategy.json; EVENTS both, MODE events): event days = CPI_DATES and FOMC_DATES. The source lists
Oct-2025 onward only; for the 5-year window the 2021-10..2025-09 US CPI release days and FOMC decision days were ADDED FROM MEMORY of the
published BLS / Fed calendars (unverified against the source calendars). The NSE session of that date (or the last session before it on an
Indian holiday) is the session before the news: at ENTRY_TIME (15:25) buy the ATM call and put (strike nearest the parity forward) of the
nearest expiry that does not expire on the next session, 1 lot each; sell at EXIT_TIME (09:30) on the next session. MODE compare is not
implemented.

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


CPI_PRE = ('2021-10-13,2021-11-10,2021-12-10,2022-01-12,2022-02-10,2022-03-10,2022-04-12,2022-05-11,2022-06-10,2022-07-13,2022-08-10,'
           '2022-09-13,2022-10-13,2022-11-10,2022-12-13,2023-01-12,2023-02-14,2023-03-14,2023-04-12,2023-05-10,2023-06-13,2023-07-12,'
           '2023-08-10,2023-09-13,2023-10-12,2023-11-14,2023-12-12,2024-01-11,2024-02-13,2024-03-12,2024-04-10,2024-05-15,2024-06-12,'
           '2024-07-11,2024-08-14,2024-09-11,2024-10-10,2024-11-13,2024-12-11,2025-01-15,2025-02-12,2025-03-12,2025-04-10,2025-05-13,'
           '2025-06-11,2025-07-15,2025-08-12,2025-09-11')
FOMC_PRE = ('2021-11-03,2021-12-15,2022-01-26,2022-03-16,2022-05-04,2022-06-15,2022-07-27,2022-09-21,2022-11-02,2022-12-14,2023-02-01,'
            '2023-03-22,2023-05-03,2023-06-14,2023-07-26,2023-09-20,2023-11-01,2023-12-13,2024-01-31,2024-03-20,2024-05-01,2024-06-12,'
            '2024-07-31,2024-09-18,2024-11-07,2024-12-18,2025-01-29,2025-03-19,2025-05-07,2025-06-18,2025-07-30,2025-09-17')


@dataclass
class Config:
    name: str = 'us_macro_night_overnight_straddle'
    cpi_dates: str = os.environ.get('CPI_DATES', CPI_PRE + ',2025-10-24,2025-12-18,2026-01-13,2026-02-13,2026-03-11,2026-04-10,2026-05-12,'
                                    '2026-06-10,2026-07-14,2026-08-12,2026-09-11')
    fomc_dates: str = os.environ.get('FOMC_DATES', FOMC_PRE + ',2025-10-29,2025-12-10,2026-01-28,2026-03-18,2026-04-29,2026-06-17,'
                                     '2026-07-29,2026-09-16')
    events: str = os.environ.get('EVENTS', 'both')
    mode: str = os.environ.get('MODE', 'events')
    entry_time: str = os.environ.get('ENTRY_TIME', '15:25')
    exit_time: str = os.environ.get('EXIT_TIME', '09:30')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    assert cfg.mode == 'events'
    ev = set()
    if cfg.events in ('both', 'cpi'):
        ev |= {datetime.date.fromisoformat(x) for x in cfg.cpi_dates.split(',') if x}
    if cfg.events in ('both', 'fomc'):
        ev |= {datetime.date.fromisoformat(x) for x in cfg.fomc_dates.split(',') if x}
    sess = io.sessions(start - datetime.timedelta(days=7), end + datetime.timedelta(days=7))
    days = sorted({max(x for x in sess if x <= e) for e in ev if any(x <= e for x in sess)})
    trades = []
    for d in [x for x in days if start <= x <= end]:
        k = sess.index(d)
        if k + 1 >= len(sess):
            continue
        nx = sess[k + 1]
        lab = next((l for l in io.labels_from(d) if (io.last_session(l) or l) > nx), None)
        day = io.Day(d, label=lab) if lab else None
        if day is None or not day.ok:
            continue
        ts, tx = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{nx} {cfg.exit_time}')
        K = day.atm(ts)
        if K is None:
            continue
        nd = io.Day(nx, label=lab)
        ent = {t: day.at(day.sym(K, t), ts) for t in ('CE', 'PE')}
        ext = {t: (nd.at(nd.sym(K, t), tx) if nd.ok else None) for t in ('CE', 'PE')}
        if any(v is None for v in list(ent.values()) + list(ext.values())):
            continue
        E, X = sum(ent.values()), sum(ext.values())
        qty = fc.lot(d, cfg.lot_mode)
        gross = (X - E) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=X * qty, buy=E * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=tx, side='long', exit_reason='after US event', strike=K, qty=qty, orders=4,
                           entry_px=round(E, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=round(E * qty)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
