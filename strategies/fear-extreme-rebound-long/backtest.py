"""VIX percentile-rank extreme → buy NIFTY — near-month futures, positional.

Rules (defaults in strategy.json):
    Signal : at a session's close, VIXrank = percent rank of the India VIX close among the
             previous RANK_LOOKBACK (100) closes; WVFrank = the same for the Williams VIX Fix
             of the rolled future, WVF = (highest close of the last WVF_PERIOD (22) bars -
             today's low) / that highest close × 100. Percent rank = share of the previous
             values strictly below today's. BUY when (VIXrank > RANK_LO 98 or WVFrank > 98)
             and (VIXrank > RANK_HI 99 or WVFrank > 99).
    Entry  : at the close of the next session, buy 1 lot of the near-month future.
    Exit   : at the close of the HOLD_DAYS (4)-th session after entry. If the contract expires
             first, close at the expiry-day close and carry the rest of the hold in the next
             month's future, bought at that same close (two trades: "expiry" + "4-day exit").
             Signals while in a trade are ignored; a signal on the session before the
             exit re-enters at the exit close.

Prices: "close" = the last 1-minute bar's close of NIFTY_F1. On a monthly expiry day the
expiring contract's close is its options parity forward at the close (F1 sometimes switches to
the next month early), and the next month's price at that close is spot's close plus next
month's basis at the next session's open (the options lake holds only the nearest two weekly
expiries, so the next monthly can't be priced from options on that day).

    python backtest.py 2021-10-01 2026-09-30
"""
import argparse
import datetime
import json
import os
import sys
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'vix_percentile_rank_extreme_buy_nifty'
    rank_lookback: int = int(os.environ.get('RANK_LOOKBACK', 100))
    rank_lo: float = float(os.environ.get('RANK_LO', 98))
    rank_hi: float = float(os.environ.get('RANK_HI', 99))
    wvf_period: int = int(os.environ.get('WVF_PERIOD', 22))
    hold_days: int = int(os.environ.get('HOLD_DAYS', 4))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def pct_rank(s, n):
    v = s.values
    out = np.full(len(v), np.nan)
    for i in range(n, len(v)):
        out[i] = 100 * np.mean(v[i - n:i] < v[i])
    return pd.Series(out, index=s.index)


def daily(m1):
    g = m1.groupby(m1.index.date)
    return pd.DataFrame({'Open': g.Open.first(), 'High': g.High.max(), 'Low': g.Low.min(), 'Close': g.Close.last(),
                         'last_ts': g.apply(lambda x: x.index[-1])})


def run_period(cfg, start, end):
    f1 = daily(fc.load('NIFTY_F1'))
    spot = daily(fc.load('NIFTY'))
    vix = daily(fc.load('INDIAVIX'))
    wvf = (f1.Close.rolling(cfg.wvf_period).max() - f1.Low) / f1.Close.rolling(cfg.wvf_period).max() * 100
    vr, wr = pct_rank(vix.Close, cfg.rank_lookback), pct_rank(wvf.dropna(), cfg.rank_lookback).reindex(f1.index)
    sig = ((vr > cfg.rank_lo) | (wr > cfg.rank_lo)) & ((vr > cfg.rank_hi) | (wr > cfg.rank_hi))
    sig = sig.reindex(f1.index).fillna(False)
    true_expiry = {last: lab for lab, last in fc.monthly_expiries()}
    expiry_days = {d: true_expiry.get(d) for d in fc.f1_roll_days()}   # F1's roll days; label only on a real expiry
    days = [d for d in f1.index if start <= d <= end]
    trades, i = [], 0

    def close_ts(d):
        return pd.Timestamp(f'{d} 15:30')

    def near_close(d):
        lab = expiry_days.get(d)
        f = fc.parity_forward(close_ts(d), lab) if lab else None
        return f if f is not None else float(f1.Close[d])

    def next_month_at_close(d):
        k = list(f1.index).index(d)
        if k + 1 >= len(f1.index):
            return None
        n = f1.index[k + 1]
        return float(spot.Close[d] + (f1.Open[n] - spot.Open.get(n, np.nan)))

    while i < len(days) - 1:
        d = days[i]
        if not sig[d]:
            i += 1; continue
        e_day = days[i + 1]
        lot = fc.lot(e_day, cfg.lot_mode)
        # an entry on an expiry day goes straight into the next month (the source books the
        # expiring contract for zero and carries on in the next month at the same close)
        entry_px = next_month_at_close(e_day) if e_day in expiry_days else float(f1.Close[e_day])
        if entry_px is None:
            i += 1; continue
        k_end = min(i + 1 + cfg.hold_days, len(days) - 1)
        seg_start, seg_px = e_day, entry_px
        for k in range(i + 2, k_end + 1):
            d2 = days[k]
            if d2 in expiry_days and k < k_end:
                x = near_close(d2)
                trades.append(fc.trade_row(CHARGES, close_ts(seg_start), close_ts(d2), 1, seg_px, x, 'expiry', lot))
                seg_start, seg_px = d2, next_month_at_close(d2)
                if seg_px is None:
                    break
        else:
            x_day = days[k_end]
            x = near_close(x_day) if x_day in expiry_days else float(f1.Close[x_day])
            trades.append(fc.trade_row(CHARGES, close_ts(seg_start), close_ts(x_day), 1, seg_px, x, f'{cfg.hold_days}-day exit', lot))
        i = max(k_end - 1, i + 1)                  # a signal on the session before the exit enters at the exit close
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
