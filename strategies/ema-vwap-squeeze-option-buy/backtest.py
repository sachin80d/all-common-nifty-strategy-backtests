"""EMA 9/20 cross + VWAP side + Bollinger squeeze release → buy the ATM option — NIFTY weekly options, intraday.

Rules (defaults in strategy.json): 5-min session-anchored bars of the back-adjusted rolled future, continuous
(WARMUP_DAYS 12); EMA 9 / 20, Bollinger(BB_LEN 20, BB_STD 2), session VWAP of the future (at the bar's last minute). Bullish on a close
ENTRY_FROM..LAST_ENTRY (09:30..14:45): EMA9 crossed above EMA20 within the last CROSS_BARS (3) bars and is still above; close > VWAP;
band width (upper − lower) / middle rose on each of the last two bars and two bars ago was in the bottom SQUEEZE_PCTILE (20) % of the
previous SQUEEZE_LOOKBACK (100) bars. Bearish mirrors. Buy 1 lot of the ATM call / put (strike nearest the parity forward, nearest
weekly) at that close. Stop −SL_PCT (15) %, target +TGT_PCT (30) % (the level, or the worse / better open); EXIT_TIME 15:15. One trade at
a time, ≤ MAX_TRADES (4) a session; none once the session's realised loss ≥ DAILY_LOSS_PCT (3) % of CAPITAL (100,000); after
PAUSE_AFTER_STOPS (3) stop-outs in a row, sit out PAUSE_SESSIONS (2) sessions.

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
    name: str = 'ema_vwap_bb_squeeze_gamma_scalp'
    sl_pct: float = float(os.environ.get('SL_PCT', 15))
    tgt_pct: float = float(os.environ.get('TGT_PCT', 30))
    bb_len: int = int(os.environ.get('BB_LEN', 20))
    bb_std: float = float(os.environ.get('BB_STD', 2.0))
    squeeze_pctile: float = float(os.environ.get('SQUEEZE_PCTILE', 20))
    squeeze_lookback: int = int(os.environ.get('SQUEEZE_LOOKBACK', 100))
    cross_bars: int = int(os.environ.get('CROSS_BARS', 3))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:30')
    last_entry: str = os.environ.get('LAST_ENTRY', '14:45')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    max_trades: int = int(os.environ.get('MAX_TRADES', 4))
    capital: float = float(os.environ.get('CAPITAL', 100000))
    daily_loss_pct: float = float(os.environ.get('DAILY_LOSS_PCT', 3.0))
    pause_after_stops: int = int(os.environ.get('PAUSE_AFTER_STOPS', 3))
    pause_sessions: int = int(os.environ.get('PAUSE_SESSIONS', 2))
    warmup_days: int = int(os.environ.get('WARMUP_DAYS', 12))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1, _ = fc.load_adjusted()
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=cfg.warmup_days * 2)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, 5)
    c = b.Close
    e9, e20 = ta.ema(c, 9), ta.ema(c, 20)
    mid, up, lo = ta.bbands(c, cfg.bb_len, cfg.bb_std)
    bw = ((up - lo) / mid).values
    vw = ta.vwap(m1).reindex(b.close_ts - pd.Timedelta(minutes=1)).values
    above = (e9 > e20).values
    n = len(b)
    sig = np.zeros(n, dtype=int)
    for i in range(cfg.squeeze_lookback + 2, n):
        if not (bw[i] > bw[i - 1] > bw[i - 2]):
            continue
        ref = bw[i - 2 - cfg.squeeze_lookback:i - 2]
        if not (100 * np.mean(ref < bw[i - 2]) < cfg.squeeze_pctile):
            continue
        rec = above[i - cfg.cross_bars:i + 1]
        if above[i] and not rec.all() and np.isfinite(vw[i]) and c.iloc[i] > vw[i]:
            sig[i] = 1
        elif not above[i] and rec.any() and np.isfinite(vw[i]) and c.iloc[i] < vw[i]:
            sig[i] = -1
    trades, streak, skip_until = [], 0, None
    days = sorted(set(b.index.date))
    for d, idx in b.groupby(b.index.date).indices.items():
        if d < start or (skip_until and d <= skip_until):
            continue
        cand = [i for i in idx if sig[i] and pd.Timestamp(f'{d} {cfg.entry_from}') <= b.close_ts.iloc[i] <= pd.Timestamp(f'{d} {cfg.last_entry}')]
        if not cand:
            continue
        day = io.Day(d)
        if not day.ok:
            continue
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        free, k, lost = None, 0, 0.0
        for i in cand:
            ct = b.close_ts.iloc[i]
            if (free and ct < free) or k >= cfg.max_trades or lost >= cfg.daily_loss_pct / 100 * cfg.capital:
                continue
            K = day.atm(ct)
            if K is None:
                continue
            s = day.sym(K, 'CE' if sig[i] > 0 else 'PE')
            e = day.at(s, ct)
            if not e:
                continue
            bb = day.bars(s)
            stop, tgt = e * (1 - cfg.sl_pct / 100), e * (1 + cfg.tgt_pct / 100)
            w = bb[(bb.index >= ct) & (bb.index < t_end)]
            out = None
            for t, o, h, l in zip(w.index, w.Open.values, w.High.values, w.Low.values):
                if l <= stop:
                    out = (t, min(stop, o) if t != ct else stop, 'premium stop'); break
                if t != ct and h >= tgt:
                    out = (t, max(tgt, o), 'premium target'); break
            if out is None:
                xp = io.price_at_or_before(bb, t_end)
                if xp is None:
                    continue
                out = (t_end, xp, 'time')
            qty = fc.lot(d, cfg.lot_mode)
            gross = (out[1] - e) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=out[1] * qty, buy=e * qty, orders=2, qty=qty)
            trades.append(dict(date=d, entry_time=ct, exit_time=out[0], side='long', exit_reason=out[2], symbol=s, qty=qty, orders=2,
                               entry_px=round(e, 2), exit_px=round(out[1], 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                               taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
            k += 1
            lost += max(0.0, -gross)
            free = out[0] + pd.Timedelta(minutes=1)
            streak = streak + 1 if out[2] == 'premium stop' else 0
            if streak >= cfg.pause_after_stops:
                j = days.index(d)
                skip_until = days[min(j + cfg.pause_sessions, len(days) - 1)]
                streak = 0
                break
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
