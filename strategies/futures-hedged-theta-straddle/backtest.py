"""Short straddle with futures delta hedging, 3 sessions to expiry — NIFTY weekly, 4 lots.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (15:00) on the session ENTRY_SESSIONS_BEFORE_EXPIRY (3) sessions before the nearest weekly's last
            session: sell the ATM call and put, LOTS (4) each. One straddle per weekly.
    Hedge : every CHECK_MIN (5) minutes, net delta in lots = −LOTS × (call Δ + put Δ) + futures lots held (Black-76 deltas on
            the minute's parity forward, from each option's own close); beyond ±DELTA_BAND_LOTS (1) the futures are traded to
            the nearest whole lot of zero (NIFTY_F1 at the next minute's open).
    Stop  : the whole position down MTM_SL_PCT (50) % of the credit (read each minute at closes; filled there).
    Exit  : EXIT_TIME (15:15) on the expiry session.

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
from greeks import b76_delta, years_to        # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'short_straddle_futures_delta_hedge_theta_harvest'
    entry_sessions_before_expiry: int = int(os.environ.get('ENTRY_SESSIONS_BEFORE_EXPIRY', 3))
    entry_time: str = os.environ.get('ENTRY_TIME', '15:00')
    delta_band_lots: float = float(os.environ.get('DELTA_BAND_LOTS', 1.0))
    check_min: int = int(os.environ.get('CHECK_MIN', 5))
    mtm_sl_pct: float = float(os.environ.get('MTM_SL_PCT', 50))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lots: int = int(os.environ.get('LOTS', 4))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    days = io.sessions(start, end + datetime.timedelta(days=10))
    labels = sorted({l for d in days for l in io.lx()[d][:1]})
    trades = []
    for lab in labels:
        xd = io.last_session(lab)
        if xd not in days:
            continue
        i = days.index(xd) - cfg.entry_sessions_before_expiry
        if i < 0 or not start <= days[i] <= end:
            continue
        d = days[i]
        lot = fc.lot(d, cfg.lot_mode)
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        day = io.Day(d, label=lab)
        k = day.atm(ts) if day.ok else None
        if k is None:
            continue
        s = {c: day.sym(k, c) for c in ('CE', 'PE')}
        e = {c: day.at(s[c], ts) for c in s}
        if None in e.values():
            continue
        C = sum(e.values()) * cfg.lots * lot
        fut = []                                          # [(lots signed, entry px)]
        fturn, fords = 0.0, 0
        out = None
        for x in days[i: days.index(xd) + 1]:
            dy = day if x == d else io.Day(x, label=lab)
            if not dy.ok:
                continue
            lo = ts if x == d else pd.Timestamp(f'{x} 09:15')
            hi = pd.Timestamp(f'{x} {cfg.exit_time}') if x == xd else pd.Timestamp(f'{x} 15:30')
            fs = dy.fwd_series()
            g = f1[(f1.index.date == x)]
            idx = pd.date_range(lo, hi - pd.Timedelta(minutes=1), freq='1min')
            cl = {c: dy.close[s[c]].reindex(idx).ffill() if s[c] in dy.close else pd.Series(np.nan, index=idx) for c in s}
            fc_ = g.Close.reindex(idx).ffill()
            for t in idx:
                pc, pp, F1 = cl['CE'].get(t), cl['PE'].get(t), fc_.get(t)
                if not (np.isfinite(pc) and np.isfinite(pp) and np.isfinite(F1)):
                    continue
                mtm = C - (pc + pp) * cfg.lots * lot + sum(n * (F1 - fp) * lot for n, fp in fut)
                if mtm <= -cfg.mtm_sl_pct / 100 * C:
                    out = (t + pd.Timedelta(minutes=1), mtm, 'MTM stop'); break
                if (t - lo).total_seconds() / 60 % cfg.check_min or t + pd.Timedelta(minutes=1) >= hi:
                    continue
                F = fs.get(t, np.nan)
                if not np.isfinite(F):
                    continue
                T = years_to(t + pd.Timedelta(minutes=1), dy.expiry)
                dc, dp = b76_delta(F, k, T, pc, 'CE'), b76_delta(F, k, T, pp, 'PE')
                if not (np.isfinite(dc) and np.isfinite(dp)):
                    continue
                net = -cfg.lots * (dc + dp) + sum(n for n, _ in fut)
                if abs(net) > cfg.delta_band_lots:
                    trade = -int(round(net))
                    px, _ = fc.price_at(g, t + pd.Timedelta(minutes=1))
                    if px is None or trade == 0:
                        continue
                    while trade and fut and np.sign(fut[-1][0]) == -np.sign(trade):          # close the newest opposite lots first
                        n, fp = fut.pop()
                        use = min(abs(n), abs(trade))
                        C += np.sign(n) * use * (px - fp) * lot                               # realise that hedge P&L into the base
                        fturn += use * px * lot; fords += 1
                        if abs(n) > use:
                            fut.append((np.sign(n) * (abs(n) - use), fp))
                        trade += int(np.sign(n)) * use
                    if trade:
                        fut.append((trade, px)); fturn += abs(trade) * px * lot; fords += 1
            if out:
                break
        if out is None:
            dx = io.Day(xd, label=lab)
            t_end = pd.Timestamp(f'{xd} {cfg.exit_time}')
            xv = [io.price_at_or_before(dx.bars(s[c]), t_end) if dx.ok else None for c in s]
            if None in xv:                                # the strike left the stored band (2026 near-ATM lakes)
                print(f'  skipped {d}: no expiry price for {k}'); continue
            xs = sum(xv)
            fx, _ = fc.price_at(f1, t_end)
            fx = fx or float(f1[f1.index.date == xd].Close.iloc[-1])
            mtm = C - xs * cfg.lots * lot + sum(n * (fx - fp) * lot for n, fp in fut)
            out = (t_end, mtm, 'expiry')
        xt, gross, why = out
        fords += len(fut)
        qty = cfg.lots * lot
        b1, t1, s1 = trade_costs(CHARGES, d, sell=sum(e.values()) * qty, buy=max(0.0, sum(e.values()) * qty - gross), orders=4, qty=qty)
        b2, t2, s2 = trade_costs(CHARGES, d, sell=fturn / 2, buy=fturn / 2, orders=max(fords, 0), qty=lot, kind='future') if fords else (0, 0, 0)
        trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='short', exit_reason=why, strike=k, expiry=xd, qty=qty,
                           orders=4 + fords, hedge_orders=fords, entry_px=round(sum(e.values()), 2), exit_px=0.0, gross_pnl=round(gross, 2),
                           slippage=s1 + s2, brokerage=b1 + b2, taxes=t1 + t2, net_pnl=round(gross - s1 - s2 - b1 - b2 - t1 - t2, 2),
                           margin=140_000 * cfg.lots, lot_size=lot))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
