"""Overnight long strangle (forward ± 100) when India VIX is elevated — NIFTY weekly options.

Rules (defaults in strategy.json; USE_GIFT_FILTER off): when yesterday's India VIX close is above VIX_TRADE_ABOVE
(14.5), ENTRY_MINUTES_BEFORE_CLOSE (5) minutes before 15:30 (15:25), buy the call nearest forward + STRIKE_OFFSET_PTS (100) and the put
nearest forward − 100 of the nearest weekly with ≥ MIN_DTE (2) calendar days left that does not expire the next morning, 1 lot each; sell
at EXIT_TIME (09:20) on the next session. No stop or target.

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
import pos_options as po                      # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'overnight_long_strangle_vix_gift_gap_filter'
    vix_trade_above: float = float(os.environ.get('VIX_TRADE_ABOVE', 14.5))
    use_gift_filter: bool = os.environ.get('USE_GIFT_FILTER', '0') == '1'
    strike_offset_pts: int = int(os.environ.get('STRIKE_OFFSET_PTS', 100))
    min_dte: int = int(os.environ.get('MIN_DTE', 2))
    entry_minutes_before_close: int = int(os.environ.get('ENTRY_MINUTES_BEFORE_CLOSE', 5))
    exit_time: str = os.environ.get('EXIT_TIME', '09:20')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    assert not cfg.use_gift_filter
    vix = fc.load('INDIAVIX')
    vc = vix.groupby(vix.index.date).Close.last()
    sess = io.sessions(start, end + datetime.timedelta(days=7))
    trades = []
    for k, d in enumerate(sess[:-1]):
        if d > end:
            break
        pv = vc[vc.index < d]
        if pv.empty or pv.iloc[-1] <= cfg.vix_trade_above:
            continue
        nx = sess[k + 1]
        lab = next((l for l in io.labels_from(d) if ((io.last_session(l) or l) - d).days >= cfg.min_dte and (io.last_session(l) or l) != nx), None)
        day = io.Day(d, label=lab) if lab else None
        if day is None or not day.ok:
            continue
        ts, tx = pd.Timestamp(f'{d} 15:30') - pd.Timedelta(minutes=cfg.entry_minutes_before_close), pd.Timestamp(f'{nx} {cfg.exit_time}')
        F = day.fwd(ts)
        if F is None:
            continue
        kc = min(day.strikes, key=lambda x: abs(x - (F + cfg.strike_offset_pts)))
        kp = min(day.strikes, key=lambda x: abs(x - (F - cfg.strike_offset_pts)))
        sc, sp = day.sym(kc, 'CE'), day.sym(kp, 'PE')
        ec, ep = day.at(sc, ts), day.at(sp, ts)
        nd = io.Day(nx, label=lab)
        xc, xp = (nd.at(sc, tx), nd.at(sp, tx)) if nd.ok else (None, None)
        if None in (ec, ep, xc, xp):
            continue
        qty = fc.lot(d, cfg.lot_mode)
        E, X = ec + ep, xc + xp
        gross = (X - E) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=X * qty, buy=E * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=tx, side='long', exit_reason='next morning', call=kc, put=kp, qty=qty, orders=4,
                           entry_px=round(E, 2), exit_px=round(X, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=round(E * qty)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
