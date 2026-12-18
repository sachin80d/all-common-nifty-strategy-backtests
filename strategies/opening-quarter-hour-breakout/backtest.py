"""Opening-range breakout, 15 min, % stop, one trade — NIFTY near-month futures.

Rules (defaults in strategy.json):
    Range : the session's high / low over the first OR_MINUTES (15) minutes from 09:15.
    Entry : from the end of the range until ENTRY_UNTIL (14:30), the first trade strictly
            above the range high → buy 1 lot; strictly below the low → sell 1 lot. First
            break only; the other side is dead for the day.
    Stop  : STOP_PCT (0.5) % of the entry price against the trade.
    Exit  : EXIT_TIME (15:15) square-off. No target, no re-entry.

Execution on 1-minute bars (the source uses ticks):
    entry : the first bar whose high (low) goes beyond the level fills BREAK_FILL_PTS (2.0)
            past the level, or at the bar's open if it opened beyond it already. A minute bar
            can't show where the breaking tick printed; on the source's own trades it landed on
            average 2.1 points past the level (median 1.3), so 2.0 is calibrated to that.
    stop  : checked from the bar after entry; fills at the stop level, or at the bar's open
            when it gaps through.
    time  : the open of the EXIT_TIME bar.
    If both sides break in the same bar, the side nearer that bar's open is taken.

    python backtest.py 2021-10-01 2026-09-30
"""
import argparse
import datetime
import json
import os
import sys
from dataclasses import dataclass, asdict

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'orb_15min_pct_stop_one_trade'
    or_minutes: int = int(os.environ.get('OR_MINUTES', 15))
    stop_pct: float = float(os.environ.get('STOP_PCT', 0.5))
    break_fill_pts: float = float(os.environ.get('BREAK_FILL_PTS', 2.0))   # see docstring
    entry_until: str = os.environ.get('ENTRY_UNTIL', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_day(day, cfg):
    t0 = pd.Timestamp(f'{day.index[0].date()} 09:15')
    t_or = t0 + pd.Timedelta(minutes=cfg.or_minutes)
    t_until = pd.Timestamp(f'{t0.date()} {cfg.entry_until}')
    t_exit = pd.Timestamp(f'{t0.date()} {cfg.exit_time}')
    rng = day[day.index < t_or]
    if rng.empty:
        return None
    hi, lo = rng.High.max(), rng.Low.min()
    side = None
    for ts, r in day[(day.index >= t_or) & (day.index < t_until)].iterrows():
        up, dn = r.High > hi, r.Low < lo
        if up and dn:
            up = abs(r.Open - hi) <= abs(r.Open - lo); dn = not up
        if up:
            side, entry, ets = 1, (r.Open if r.Open > hi else hi + cfg.break_fill_pts), ts
        elif dn:
            side, entry, ets = -1, (r.Open if r.Open < lo else lo - cfg.break_fill_pts), ts
        if side:
            break
    if not side:
        return None
    stop = entry * (1 - side * cfg.stop_pct / 100)
    for ts, r in day[(day.index > ets) & (day.index < t_exit)].iterrows():
        if (side > 0 and r.Low <= stop) or (side < 0 and r.High >= stop):
            px = min(stop, r.Open) if side > 0 else max(stop, r.Open)
            return fc.trade_row(CHARGES, ets, ts, side, entry, px, f'stop {cfg.stop_pct:.2f}%', fc.lot(t0.date(), cfg.lot_mode),
                                range_high=hi, range_low=lo)
    px, at = fc.price_at(day, t_exit)
    if px is None:
        px, at = float(day.Close.iloc[-1]), day.index[-1]
    return fc.trade_row(CHARGES, ets, at, side, entry, px, f'time {cfg.exit_time}', fc.lot(t0.date(), cfg.lot_mode),
                        range_high=hi, range_low=lo)


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start) & (m1.index.date <= end)]
    trades = [t for _, day in m1.groupby(m1.index.date) if (t := run_day(day, cfg))]
    return pd.DataFrame(trades)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('start', nargs='?', default='2021-10-01')
    ap.add_argument('end', nargs='?', default='2026-09-30')
    a = ap.parse_args()
    cfg = Config()
    print(f'{cfg.name}: {asdict(cfg)}')
    out_dir = os.path.join(HERE, 'trade_logs')
    start, end = datetime.date.fromisoformat(a.start), datetime.date.fromisoformat(a.end)
    fc.report(run_period(cfg, start, end), cfg.name, start, end, out_dir, run_tag=cfg.run_tag)


if __name__ == '__main__':
    main()
