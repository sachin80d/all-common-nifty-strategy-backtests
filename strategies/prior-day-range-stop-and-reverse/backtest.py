"""Previous-day high / low breakout, stop-and-reverse — NIFTY near-month futures, always in.

Rules (defaults in strategy.json):
    Levels: each session, from the previous session's NIFTY_F1 daily bar: buy level = PDH + FILTER_PTS
            (1), sell level = PDL − 1.
    Trade : the first trade at / above the buy level goes long (reversing a short), at / below the sell
            level short (reversing a long) — at the level, or the minute's open on a gap through it.
            LONG_ONLY (off) would only close longs at the sell level. Positions carry overnight.
    Roll  : on a monthly expiry (F1 roll) day the position closes at ROLL_TIME (15:15) ("monthly roll")
            and the same side reopens at the next session's first trade on the new contract.
    End   : closed at the last bar of the window.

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
import ta                                     # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'pdh_pdl_breakout_futures_and_option_buy'
    filter_pts: float = float(os.environ.get('FILTER_PTS', 1.0))
    long_only: bool = os.environ.get('LONG_ONLY', '0') == '1'
    roll_time: str = os.environ.get('ROLL_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=7)) & (m1.index.date <= end)]
    dd = ta.daily(m1)
    dd.index = dd.index.date
    rolls = set(fc.f1_roll_days())
    days = [d for d in dd.index if start <= d <= end]
    t_roll = datetime.time.fromisoformat(cfg.roll_time)
    trades, pos, reopen = [], None, None

    def close(ts, px, why):
        nonlocal pos
        side, et, ep, lot = pos
        trades.append(fc.trade_row(CHARGES, et, ts, side, ep, px, why, lot))
        pos = None

    for d in days:
        prev = dd[dd.index < d]
        if prev.empty:
            continue
        up, dn = prev.High.iloc[-1] + cfg.filter_pts, prev.Low.iloc[-1] - cfg.filter_pts
        g = m1[m1.index.date == d]
        lot = fc.lot(d, cfg.lot_mode)
        if reopen:
            pos = (reopen, g.index[0], float(g.Open.iloc[0]), lot); reopen = None
        for ts, o, h, l in zip(g.index, g.Open, g.High, g.Low):
            if d in rolls and ts.time() >= t_roll:
                if pos:
                    reopen = pos[0]
                    close(ts, o, 'monthly roll')
                break
            if h >= up and (pos is None or pos[0] < 0):
                px = max(up, o)
                if pos:
                    close(ts, px, 'PDH break')
                pos = (1, ts, px, lot)
            if l <= dn and (pos is None or pos[0] > 0):
                px = min(dn, o)
                if pos:
                    close(ts, px, 'PDL break')
                if not cfg.long_only:
                    pos = (-1, ts, px, lot)
    if pos:
        close(m1.index[-1], float(m1.Close.iloc[-1]), 'end of test')
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
