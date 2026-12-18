"""Double Supertrend agreement (10,3 and 30,9) — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json):
    Bars  : BAR_MINUTES (5) bars of NIFTY_F1 from 09:15, continuous; Supertrend(FAST 10, 3) and Supertrend(SLOW 30, 9).
    Entry : flat, a bar closes with BOTH up while at least one was not up the bar before → buy at the next trade; both down
            with one newly down → sell (DIRECTION both). Signal bars ENTRY_FROM..ENTRY_TO (09:20-15:00).
    Exit  : the FAST Supertrend flips against the trade → out at the next trade (and, if that bar puts both the other way,
            the opposite trade opens there); EXIT_TIME 15:15.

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
    name: str = 'double_supertrend_agreement'
    fast_period: int = int(os.environ.get('FAST_PERIOD', 10))
    fast_mult: float = float(os.environ.get('FAST_MULT', 3.0))
    slow_period: int = int(os.environ.get('SLOW_PERIOD', 30))
    slow_mult: float = float(os.environ.get('SLOW_MULT', 9.0))
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 5))
    direction: str = os.environ.get('DIRECTION', 'both')
    entry_from: str = os.environ.get('ENTRY_FROM', '09:20')
    entry_to: str = os.environ.get('ENTRY_TO', '15:00')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=15)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    fd, _ = ta.supertrend(b, cfg.fast_period, cfg.fast_mult)
    sd, _ = ta.supertrend(b, cfg.slow_period, cfg.slow_mult)
    t0, t1, tx = (datetime.time.fromisoformat(x) for x in (cfg.entry_from, cfg.entry_to, cfg.exit_time))
    trades, pos = [], None
    for i in range(1, len(b)):
        ct = b.close_ts.iloc[i]
        d = ct.date()
        if d < start:
            continue
        g = None
        if pos and (pos[1].date() != d or ct.time() >= tx):
            pd_ = pos[1].date()
            gg = m1[m1.index.date == pd_]
            xp, xt = fc.price_at(gg, pd.Timestamp(f'{pd_} {cfg.exit_time}'))
            if xp is None:
                xp, xt = float(gg.Close.iloc[-1]), gg.index[-1]
            trades.append(fc.trade_row(CHARGES, pos[1], xt, pos[0], pos[2], xp, f'time {cfg.exit_time}', fc.lot(pd_, cfg.lot_mode)))
            pos = None
        if pos and fd.iloc[i] != pos[0]:
            xp, xt = fc.price_at(m1, ct)
            if xp is not None:
                trades.append(fc.trade_row(CHARGES, pos[1], xt, pos[0], pos[2], xp, 'fast Supertrend flip', fc.lot(d, cfg.lot_mode)))
            pos = None
        if pos is None and t0 <= ct.time() <= t1:
            up = fd.iloc[i] > 0 and sd.iloc[i] > 0 and not (fd.iloc[i - 1] > 0 and sd.iloc[i - 1] > 0)
            dn = fd.iloc[i] < 0 and sd.iloc[i] < 0 and not (fd.iloc[i - 1] < 0 and sd.iloc[i - 1] < 0)
            side = 1 if up else -1 if (dn and cfg.direction == 'both') else 0
            if side:
                ep, et = fc.price_at(m1, ct)
                if ep is not None and et.date() == d:
                    pos = (side, et, ep)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
