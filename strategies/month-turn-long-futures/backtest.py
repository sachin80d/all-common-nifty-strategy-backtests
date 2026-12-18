"""Turn-of-the-month long — NIFTY near-month futures.

Rules (defaults in strategy.json):
    Entry : at the close (last print) of the session ENTRY_DAYS_BEFORE − 1 (1) sessions before the month's
            last session (the second-to-last), buy 1 near-month future. SMA_FILTER (0 = off).
    Exit  : at the close of the EXIT_DAY (3rd) session of the new month. No stop / target.
    Roll  : held through an expiry inside the hold on the back-adjusted rolled future (fut_common.run_schedule
            carry=True: 2 more orders per roll); an entry on the expiry day is the next month's contract.

    python backtest.py 2021-10-01 2026-09-30
"""
import os
import sys
from dataclasses import dataclass

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'turn_of_month_long_futures'
    entry_days_before: int = int(os.environ.get('ENTRY_DAYS_BEFORE', 2))
    exit_day: int = int(os.environ.get('EXIT_DAY', 3))
    sma_filter: int = int(os.environ.get('SMA_FILTER', 0))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1, _ = fc.load_adjusted()
    m1 = m1[(m1.index.date >= start - pd.Timedelta(days=300)) & (m1.index.date <= end + pd.Timedelta(days=10))]
    last = m1.groupby(m1.index.date).apply(lambda g: (g.index[-1], float(g.Close.iloc[-1])))
    days = list(last.index)
    dc = pd.Series([x[1] for x in last.values], index=days)
    sma = ta.sma(dc, cfg.sma_filter) if cfg.sma_filter > 0 else None
    months = sorted({(d.year, d.month) for d in days})
    sched = []
    for (y, m), (y2, m2) in zip(months, months[1:]):
        md = [d for d in days if (d.year, d.month) == (y, m)]
        nd = [d for d in days if (d.year, d.month) == (y2, m2)]
        if len(md) < cfg.entry_days_before or len(nd) < cfg.exit_day:
            continue
        ed, xd = md[-cfg.entry_days_before], nd[cfg.exit_day - 1]
        if not start <= ed <= end or (sma is not None and not dc[ed] > sma[ed]):
            continue
        sched.append((last[ed][0], 1, 'entry', last[ed][1]))
        sched.append((last[xd][0], 0, f'TOM exit (session {cfg.exit_day})', last[xd][1]))
    return fc.run_schedule(m1[m1.index.date >= start], sched, CHARGES, cfg.lot_mode, carry=True)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
