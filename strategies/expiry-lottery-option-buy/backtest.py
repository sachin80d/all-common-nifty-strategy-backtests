"""Expiry-day hero-zero — buy a ~₹10 OTM option on a late breakout, NIFTY weekly expiry day.

Rules (defaults in strategy.json):
    Entry : only on the weekly's expiry day (its last listed session). Range = NIFTY_F1 session high /
            low up to ENTRY_START (14:00). ENTRY_START..ENTRY_END (14:30): the first minute trading
            above the high buys a call, below the low a put — the OTM option of the expiring weekly
            priced closest to MAX_PREMIUM (₹10) without exceeding it. LOTS (2) lots, one trade a day.
    Stop  : STOP_PCT (0 = none).
    Target: the option at TARGET_MULTIPLE (5) × the price paid (at that level, or the better open).
    Exit  : EXIT_TIME (15:25).

Option prices: the close of the breakout minute (the breaking tick is inside it).

    python backtest.py 2021-10-01 2026-09-30
"""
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


@dataclass
class Config:
    name: str = 'expiry_day_hero_zero_otm_buy'
    entry_start: str = os.environ.get('ENTRY_START', '14:00')
    entry_end: str = os.environ.get('ENTRY_END', '14:30')
    max_premium: float = float(os.environ.get('MAX_PREMIUM', 10.0))
    target_multiple: float = float(os.environ.get('TARGET_MULTIPLE', 5.0))
    stop_pct: float = float(os.environ.get('STOP_PCT', 0))
    exit_time: str = os.environ.get('EXIT_TIME', '15:25')
    lots: int = int(os.environ.get('LOTS', 2))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    trades, skips = [], {}
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok or day.dte != 0:
            continue
        g = f1[f1.index.date == d]
        t0, t1, t_end = (pd.Timestamp(f'{d} {x}') for x in (cfg.entry_start, cfg.entry_end, cfg.exit_time))
        pre = g[g.index < t0]
        if pre.empty:
            continue
        hi, lo = pre.High.max(), pre.Low.min()
        w = g[(g.index >= t0) & (g.index <= t1)]
        br = w[(w.High > hi) | (w.Low < lo)]
        if br.empty:
            continue
        ts = br.index[0]
        typ = 'CE' if br.High.iloc[0] > hi else 'PE'
        F = day.fwd(ts + pd.Timedelta(minutes=1))
        row = day.close.loc[ts] if ts in day.close.index else None
        if row is None or F is None:
            skips['no chain'] = skips.get('no chain', 0) + 1; continue
        c = [(int(s[len(day.p):-2]), p) for s, p in row.items() if s.endswith(typ) and p == p and p <= cfg.max_premium]
        c = [(k, p) for k, p in c if (k > F if typ == 'CE' else k < F)]
        if not c:
            skips['no OTM option at or under the premium'] = skips.get('no OTM option at or under the premium', 0) + 1; continue
        k, e = max(c, key=lambda x: x[1])
        s = day.sym(k, typ)
        b = day.bars(s)
        a = b[(b.index > ts) & (b.index < t_end)]
        tgt = e * cfg.target_multiple
        hit = a[a.High >= tgt]
        xt, xp, why = t_end, io.price_at_or_before(b, t_end), 'time'
        if cfg.stop_pct > 0:
            st = io.long_leg_exit(b, e, ts + pd.Timedelta(minutes=1), t_end, e * (1 - cfg.stop_pct / 100))
            if st and (hit.empty or st[1] <= hit.index[0]):
                xp, xt, why = st[0], st[1], 'stop'
        if len(hit) and why == 'time':
            xt, xp, why = hit.index[0], max(tgt, float(hit.Open.iloc[0])), f'{cfg.target_multiple:g}x target'
        qty = fc.lot(d, cfg.lot_mode) * cfg.lots
        gross = (xp - e) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='long', exit_reason=why, symbol=s, qty=qty, orders=2,
                           entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip,
                           brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
    if skips:
        print('  skipped:', skips)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
