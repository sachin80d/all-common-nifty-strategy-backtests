"""RSI above 50 with a higher high → long NIFTY futures until RSI drops below 50 — intraday.

Rules (defaults in strategy.json): BAR_MINUTES (5) session-anchored bars of NIFTY_F1; Wilder RSI(RSI_LEN 14) on the
back-adjusted closes, running across sessions. A bar closing ENTRY_FROM..ENTRY_TO (09:30..15:00) with RSI > RSI_ENTRY (50) and a high above
the previous bar's high buys 1 lot at the next print; a bar closing with RSI < RSI_EXIT (50) sells at the next print; EXIT_TIME 15:15. Long
only, one trade at a time; the next qualifying bar after an exit re-enters.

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


@dataclass
class Config:
    name: str = 'rsi50_higher_high_buy'
    rsi_len: int = int(os.environ.get('RSI_LEN', 14))
    rsi_entry: float = float(os.environ.get('RSI_ENTRY', 50.0))
    rsi_exit: float = float(os.environ.get('RSI_EXIT', 50.0))
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:30')
    entry_to: str = os.environ.get('ENTRY_TO', '15:00')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    adj, _ = fc.load_adjusted()
    adj = adj[(adj.index.date >= start - datetime.timedelta(days=10)) & (adj.index.date <= end)]
    raw = fc.load('NIFTY_F1')
    raw = raw[(raw.index.date >= start) & (raw.index.date <= end)]
    ab = fc.session_bars(adj, cfg.bar_minutes)
    rsi = ta.rsi(ab.Close, cfg.rsi_len)
    hh = ab.High > ab.High.shift()
    trades = []
    for d, idx in ab.groupby(ab.index.date).indices.items():
        if d < start:
            continue
        g = raw[raw.index.date == d]
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        pos = None
        for i in idx:
            ct = ab.close_ts.iloc[i]
            if ct > t_end:
                break
            if pos and rsi.iloc[i] < cfg.rsi_exit and ct < t_end:
                xp, xt = fc.price_at(g, ct)
                if xp is not None:
                    trades.append(fc.trade_row(CHARGES, pos[0], xt, 1, pos[1], xp, f'RSI < {cfg.rsi_exit:g}', fc.lot(d, cfg.lot_mode)))
                    pos = None
                    continue
            if pos is None and rsi.iloc[i] > cfg.rsi_entry and hh.iloc[i] and                     pd.Timestamp(f'{d} {cfg.entry_from}') <= ct <= pd.Timestamp(f'{d} {cfg.entry_to}'):
                ep, et = fc.price_at(g, ct)
                if ep is not None:
                    pos = (et, ep)
        if pos:
            xt, xp, _ = fc.exit_scan(g, t_end, 1, None, None, t_end)
            trades.append(fc.trade_row(CHARGES, pos[0], xt, 1, pos[1], xp, 'time 15:15', fc.lot(d, cfg.lot_mode)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
