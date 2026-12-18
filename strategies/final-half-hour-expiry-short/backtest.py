"""Expiry day, last 30 minutes: sell the first strikes 1% outside the forward, 2x stops — NIFTY weekly options.

Rules (defaults in strategy.json): only on the nearest weekly's last session. At MINUTES_BEFORE_CLOSE (30) before
15:30 (15:00; the 15:30-15:40 minutes from Aug 2026 are not in our data, so 15:00 throughout), reference = the expiring series' parity
forward: sell the first listed call ≥ reference × (1 + BAND_PCT 1 %) and the first put ≤ reference × (1 − 1 %) (SIDES both), 1 lot each;
a side priced under MIN_PREMIUM (0.1) is skipped. Each leg stops on its own at SL_MULTIPLE (2) × its sale price (the level, or the worse
open). Otherwise held to the session's last print (the settlement stand-in).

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
    name: str = 'expiry_day_last_30min_otm_sell_1pct_band'
    minutes_before_close: int = int(os.environ.get('MINUTES_BEFORE_CLOSE', 30))
    band_pct: float = float(os.environ.get('BAND_PCT', 1.0))
    sides: str = os.environ.get('SIDES', 'both')
    sl_multiple: float = float(os.environ.get('SL_MULTIPLE', 2.0))
    min_premium: float = float(os.environ.get('MIN_PREMIUM', 0.1))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok or day.expiry != d:
            continue
        ts = pd.Timestamp(f'{d} 15:30') - pd.Timedelta(minutes=cfg.minutes_before_close)
        F = day.fwd(ts)
        if F is None:
            continue
        picks = []
        if cfg.sides in ('both', 'call'):
            k = next((k for k in day.strikes if k >= F * (1 + cfg.band_pct / 100)), None)
            picks += [day.sym(k, 'CE')] if k else []
        if cfg.sides in ('both', 'put'):
            k = next((k for k in reversed(day.strikes) if k <= F * (1 - cfg.band_pct / 100)), None)
            picks += [day.sym(k, 'PE')] if k else []
        legs = []
        for s in picks:
            e = day.at(s, ts)
            if not e or e < cfg.min_premium:
                continue
            bb = day.bars(s)
            hit = io.short_leg_exit(bb, e, ts, ts + pd.Timedelta(hours=1), e * cfg.sl_multiple)
            if hit:
                legs.append((s, e, hit[0], hit[1], 'leg 2x stop'))
            else:
                w = bb[bb.index >= ts]
                legs.append((s, e, float(w.Close.iloc[-1]) if len(w) else e, w.index[-1] if len(w) else ts, 'settlement'))
        if not legs:
            continue
        qty = fc.lot(d, cfg.lot_mode)
        E, X = sum(x[1] for x in legs), sum(x[2] for x in legs)
        gross = (E - X) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=E * qty, buy=X * qty, orders=2 * len(legs), qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=max(x[3] for x in legs), side='short',
                           exit_reason='leg 2x stop' if any(x[4] != 'settlement' for x in legs) else 'settlement',
                           symbols=' '.join(x[0] for x in legs), qty=qty, orders=2 * len(legs), entry_px=round(E, 2), exit_px=round(X, 2),
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
