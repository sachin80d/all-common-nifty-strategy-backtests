"""OI-change sums: put vs call writing bias plus the other side's writers exiting — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json):
    Strikes: K0 = the listed strike nearest the nearest (not expiring today) weekly's parity forward, and the next
            STRIKES_IN_SUM − 1 (2) strikes above it.
    OI chg: OI now − OI at the previous session's last bar (options archive), per strike and side.
    Sums  : CallSum, PutSum over those strikes. Bias bullish when PutSum > CallSum, bearish when CallSum > PutSum.
    Exits : "call exits" when CallSum < 0 or the call OI change at the farthest strike is negative; "put exits" when PutSum < 0
            or the put OI change at K0 is negative.
    Entry : every CHECK_MINUTES (1) from ENTRY_FROM to ENTRY_TO (09:30-14:45): bullish bias and call exits → buy 1 future; bearish
            bias and put exits → sell; one at a time, ≤ MAX_TRADES_PER_DAY (3).
    Exit  : the first check where the bias flips against the trade ("bias flip"); EXIT_TIME 15:15.

    python backtest.py 2021-10-01 2026-09-30
"""
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import intra_options as io                    # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'oi_change_sum_writing_exits_signal'
    strikes_in_sum: int = int(os.environ.get('STRIKES_IN_SUM', 3))
    check_minutes: int = int(os.environ.get('CHECK_MINUTES', 1))
    max_trades_per_day: int = int(os.environ.get('MAX_TRADES_PER_DAY', 3))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:30')
    entry_to: str = os.environ.get('ENTRY_TO', '14:45')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    days = io.sessions(start - pd.Timedelta(days=7), end)
    trades = []
    for p, d in zip(days, days[1:]):
        if d < start:
            continue
        day = io.Day(d, min_dte=1)
        prev = io.Day(p, label=day.label) if day.ok else None
        if not day.ok or not prev or not prev.ok or 'OI' not in day.ch:
            continue
        oi = day.ch.pivot_table(index=day.ch.index, columns='symbol', values='OI').ffill()
        ref = prev.ch.pivot_table(index=prev.ch.index, columns='symbol', values='OI').ffill().iloc[-1]
        F0 = day.fwd(pd.Timestamp(f'{d} 09:30'))
        if F0 is None:
            continue
        k0 = min(day.strikes, key=lambda x: abs(x - F0))
        i0 = day.strikes.index(k0)
        ks = day.strikes[i0: i0 + cfg.strikes_in_sum]
        g = f1[f1.index.date == d]
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        cs = [day.sym(k, 'CE') for k in ks]
        ps = [day.sym(k, 'PE') for k in ks]

        def state(ts):
            r = oi[oi.index < ts]
            if r.empty:
                return None
            r = r.iloc[-1]
            ch = lambda s: (r.get(s, np.nan) - ref.get(s, np.nan))
            C, P = np.nansum([ch(s) for s in cs]), np.nansum([ch(s) for s in ps])
            bias = 1 if P > C else -1 if C > P else 0
            call_exit = C < 0 or ch(cs[-1]) < 0
            put_exit = P < 0 or ch(ps[0]) < 0
            return bias, call_exit, put_exit

        n, pos = 0, None
        for ts in pd.date_range(f'{d} {cfg.entry_from}', t_end, freq=f'{cfg.check_minutes}min'):
            s = state(ts)
            if s is None:
                continue
            bias, ce_x, pe_x = s
            if pos:
                if bias == -pos[0] or ts >= t_end:
                    px, at = fc.price_at(g, ts)
                    if px is None:
                        px, at = float(g.Close.iloc[-1]), g.index[-1]
                    trades.append(fc.trade_row(CHARGES, pos[1], at, pos[0], pos[2], px, 'bias flip' if ts < t_end else 'time 15:15', fc.lot(d, cfg.lot_mode)))
                    pos = None
                continue
            if ts > pd.Timestamp(f'{d} {cfg.entry_to}') or n >= cfg.max_trades_per_day:
                continue
            side = 1 if (bias > 0 and ce_x) else -1 if (bias < 0 and pe_x) else 0
            if side:
                px, at = fc.price_at(g, ts)
                if px is not None:
                    pos, n = (side, at, px), n + 1
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
