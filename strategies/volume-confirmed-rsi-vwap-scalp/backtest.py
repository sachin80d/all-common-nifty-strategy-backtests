"""VWAP side + 2x volume + RSI crossing 50 → buy the ATM option, scaled exits — NIFTY weekly options, intraday (LOTS 10).

Rules (defaults in strategy.json): India VIX's previous close VIX_MIN..VIX_MAX (12..18). 5-min session-anchored
bars of NIFTY_F1: volume = summed 1-min quantity, Wilder RSI(RSI_N 14) on the back-adjusted closes (continuous), session VWAP at the bar's
last minute. A bar closing ENTRY_START..ENTRY_END (09:30..14:45) above VWAP, volume > VOL_MULT (2) × the previous VOL_AVG_BARS (20) bars'
average, RSI crossing up through 50 → buy LOTS (10) of the ATM call (nearest weekly, strike nearest the parity forward) at that close;
the mirror buys the ATM put. Stop: everything when the option is SL_PCT (27.5) % below entry (the level or the worse open). T1_SHARE_PCT
(50) % of the lots at +T1_PCT (35) %, T2_SHARE_PCT (30) % at +T2_PCT (70) % (whole lots, the level or the better open); the rest exits
MAX_HOLD_MIN (45) after entry, or EXIT_TIME 15:15. One trade at a time, ≤ MAX_TRADES (4) a session, none once the session's closed trades
have lost DAILY_LOSS_PCT (4) % of CAPITAL (200,000); an open trade closes at a minute's close where closed P&L + its own ≤ that loss.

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
    name: str = 'vwap_rsi_volume_option_scalp'
    vol_mult: float = float(os.environ.get('VOL_MULT', 2.0))
    vol_avg_bars: int = int(os.environ.get('VOL_AVG_BARS', 20))
    rsi_n: int = int(os.environ.get('RSI_N', 14))
    vix_min: float = float(os.environ.get('VIX_MIN', 12.0))
    vix_max: float = float(os.environ.get('VIX_MAX', 18.0))
    sl_pct: float = float(os.environ.get('SL_PCT', 27.5))
    t1_pct: float = float(os.environ.get('T1_PCT', 35))
    t1_share_pct: float = float(os.environ.get('T1_SHARE_PCT', 50))
    t2_pct: float = float(os.environ.get('T2_PCT', 70))
    t2_share_pct: float = float(os.environ.get('T2_SHARE_PCT', 30))
    max_hold_min: int = int(os.environ.get('MAX_HOLD_MIN', 45))
    entry_start: str = os.environ.get('ENTRY_START', '09:30')
    entry_end: str = os.environ.get('ENTRY_END', '14:45')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    max_trades: int = int(os.environ.get('MAX_TRADES', 4))
    daily_loss_pct: float = float(os.environ.get('DAILY_LOSS_PCT', 4.0))
    capital: float = float(os.environ.get('CAPITAL', 200000))
    lots: int = int(os.environ.get('LOTS', 10))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    adj, _ = fc.load_adjusted()
    adj = adj[(adj.index.date >= start - datetime.timedelta(days=10)) & (adj.index.date <= end)]
    raw = fc.load('NIFTY_F1')
    raw = raw[(raw.index.date >= start - datetime.timedelta(days=10)) & (raw.index.date <= end)]
    b = fc.session_bars(raw, 5)
    rsi = ta.rsi(fc.session_bars(adj, 5).Close, cfg.rsi_n).reindex(b.index)
    av = b.Volume.rolling(cfg.vol_avg_bars).mean().shift()
    vw = ta.vwap(raw).reindex(b.close_ts - pd.Timedelta(minutes=1)).values
    up = (b.Close > vw) & (b.Volume > cfg.vol_mult * av) & (rsi > 50) & (rsi.shift() <= 50)
    dn = (b.Close < vw) & (b.Volume > cfg.vol_mult * av) & (rsi < 50) & (rsi.shift() >= 50)
    vix = fc.load('INDIAVIX')
    vc = vix.groupby(vix.index.date).Close.last()
    limit = cfg.daily_loss_pct / 100 * cfg.capital
    trades = []
    for d, idx in b.groupby(b.index.date).indices.items():
        if d < start:
            continue
        pv = vc[vc.index < d]
        if pv.empty or not (cfg.vix_min <= pv.iloc[-1] <= cfg.vix_max):
            continue
        cand = [i for i in idx if (up.iloc[i] or dn.iloc[i]) and pd.Timestamp(f'{d} {cfg.entry_start}') <= b.close_ts.iloc[i] <= pd.Timestamp(f'{d} {cfg.entry_end}')]
        if not cand:
            continue
        day = io.Day(d)
        if not day.ok:
            continue
        t_eod = pd.Timestamp(f'{d} {cfg.exit_time}')
        free, n, closed = None, 0, 0.0
        for i in cand:
            ct = b.close_ts.iloc[i]
            if (free and ct < free) or n >= cfg.max_trades or closed <= -limit:
                continue
            K = day.atm(ct)
            if K is None:
                continue
            s = day.sym(K, 'CE' if up.iloc[i] else 'PE')
            e = day.at(s, ct)
            if not e:
                continue
            ls = fc.lot(d, cfg.lot_mode)
            lots = cfg.lots
            q1 = int(round(lots * cfg.t1_share_pct / 100))
            q2 = int(round(lots * cfg.t2_share_pct / 100))
            left, pnl, sold, why, xt = lots, 0.0, 0.0, None, None
            bb = day.bars(s)
            t_end = min(ct + pd.Timedelta(minutes=cfg.max_hold_min), t_eod)
            w = bb[(bb.index >= ct) & (bb.index < t_end)]
            stop, t1, t2 = e * (1 - cfg.sl_pct / 100), e * (1 + cfg.t1_pct / 100), e * (1 + cfg.t2_pct / 100)
            done1 = done2 = False
            parts = 0
            for t, o, h, l, c in zip(w.index, w.Open.values, w.High.values, w.Low.values, w.Close.values):
                if l <= stop:
                    px = stop if t == ct else min(stop, o)
                    pnl += (px - e) * left * ls; sold += px * left * ls; left = 0; why, xt = 'leg premium stop', t; parts += 1; break
                if t != ct and not done1 and h >= t1 and q1:
                    px = max(t1, o); pnl += (px - e) * q1 * ls; sold += px * q1 * ls; left -= q1; done1 = True; parts += 1
                if t != ct and done1 and not done2 and h >= t2 and q2:
                    px = max(t2, o); pnl += (px - e) * q2 * ls; sold += px * q2 * ls; left -= q2; done2 = True; parts += 1
                if left and closed + pnl + (c - e) * left * ls <= -limit:
                    pnl += (c - e) * left * ls; sold += c * left * ls; left = 0; why, xt = 'daily loss limit', t + pd.Timedelta(minutes=1); parts += 1; break
                if not left:
                    why, xt = 'target', t; break
            if left:
                px = io.price_at_or_before(bb, t_end)
                if px is None:
                    continue
                pnl += (px - e) * left * ls; sold += px * left * ls; parts += 1
                why, xt = ('max hold' if t_end < t_eod else 'time'), t_end
            qty = lots * ls
            brk, tax, slip = trade_costs(CHARGES, d, sell=sold, buy=e * qty, orders=1 + parts, qty=qty)
            trades.append(dict(date=d, entry_time=ct, exit_time=xt, side='long', exit_reason=why, symbol=s, qty=qty, orders=1 + parts,
                               entry_px=round(e, 2), exit_px=round(sold / qty, 2), gross_pnl=round(pnl, 2), slippage=slip, brokerage=brk,
                               taxes=tax, net_pnl=round(pnl - slip - brk - tax, 2), margin=round(e * qty)))
            closed += pnl
            n += 1
            free = xt + pd.Timedelta(seconds=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
