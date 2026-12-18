"""EMA 20 / 50 trend + volume-spike breakout + RSI — NIFTY intraday ATM option buy.

Rules (defaults in strategy.json):
    Bars  : 5-min bars of NIFTY_F1, continuous; volume = the future's traded quantity.
    Entry : at a bar close, for a CALL: volume ≥ VOL_MULT (1.4) × the previous VOL_AVG_BARS (20) bars' average; EMA20 > EMA50 and
            EMA20 rising; EMA20 crossed above EMA50 on this bar or the close ≥ NEAR_HIGH_PCT (99.8) % of the previous LOOKBACK (12)
            bars' high; RSI(14) ≥ RSI_LONG (58). The mirror buys the PUT. ATM, nearest weekly, 1 lot, at the bar's close (the next
            minute's open). One position at a time. The session after a futures expiry is skipped.
    Exits : STOP_RS (₹500) loss / TARGET_R (2) × ₹500 gain on the option (at the level or the worse / better open); EXIT_TIME 15:14.
            No new entry after LAST_ENTRY (14:45), MAX_TRADES (5) a day, or once the day's closed trades lost DAILY_STOP_RS (₹1,000).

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
import intra_options as io                    # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'ema20_50_volume_spike_breakout_momentum'
    ema_fast: int = int(os.environ.get('EMA_FAST', 20))
    ema_slow: int = int(os.environ.get('EMA_SLOW', 50))
    lookback: int = int(os.environ.get('LOOKBACK', 12))
    near_high_pct: float = float(os.environ.get('NEAR_HIGH_PCT', 99.8))
    vol_mult: float = float(os.environ.get('VOL_MULT', 1.4))
    vol_avg_bars: int = int(os.environ.get('VOL_AVG_BARS', 20))
    rsi_long: float = float(os.environ.get('RSI_LONG', 58))
    stop_rs: float = float(os.environ.get('STOP_RS', 500))
    target_r: float = float(os.environ.get('TARGET_R', 2.0))
    daily_stop_rs: float = float(os.environ.get('DAILY_STOP_RS', 1000))
    max_trades: int = int(os.environ.get('MAX_TRADES', 5))
    last_entry: str = os.environ.get('LAST_ENTRY', '14:45')
    exit_time: str = os.environ.get('EXIT_TIME', '15:14')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    f1 = f1[(f1.index.date >= start - datetime.timedelta(days=10)) & (f1.index.date <= end)]
    b = fc.session_bars(f1, 5)
    ef, es, rsi = ta.ema(b.Close, cfg.ema_fast), ta.ema(b.Close, cfg.ema_slow), ta.rsi(b.Close)
    vavg = b.Volume.rolling(cfg.vol_avg_bars).mean().shift()
    hh, ll = b.High.rolling(cfg.lookback).max().shift(), b.Low.rolling(cfg.lookback).min().shift()
    rolls = sorted(fc.f1_roll_days())
    days = sorted(set(f1.index.date))
    skip = {days[days.index(r) + 1] for r in rolls if r in days and days.index(r) + 1 < len(days)}
    trades = []
    for d in io.sessions(start, end):
        if d in skip:
            continue
        idx = [i for i in range(len(b)) if b.index[i].date() == d]
        if not idx:
            continue
        day = io.Day(d)
        if not day.ok:
            continue
        t_end, t_last = pd.Timestamp(f'{d} {cfg.exit_time}'), pd.Timestamp(f'{d} {cfg.last_entry}')
        qty = fc.lot(d, cfg.lot_mode)
        n, lost, busy = 0, 0.0, None
        for i in idx:
            ct = b.close_ts.iloc[i]
            if ct > t_last or n >= cfg.max_trades or lost >= cfg.daily_stop_rs or (busy is not None and ct < busy) or i < 1:
                continue
            c = b.Close.iloc[i]
            spike = b.Volume.iloc[i] >= cfg.vol_mult * vavg.iloc[i]
            up = spike and ef.iloc[i] > es.iloc[i] and ef.iloc[i] > ef.iloc[i - 1] and \
                ((ef.iloc[i - 1] <= es.iloc[i - 1]) or c >= cfg.near_high_pct / 100 * hh.iloc[i]) and rsi.iloc[i] >= cfg.rsi_long
            dn = spike and ef.iloc[i] < es.iloc[i] and ef.iloc[i] < ef.iloc[i - 1] and \
                ((ef.iloc[i - 1] >= es.iloc[i - 1]) or c <= (2 - cfg.near_high_pct / 100) * ll.iloc[i]) and rsi.iloc[i] <= 100 - cfg.rsi_long
            if not (up or dn):
                continue
            k = day.atm(ct)
            s = day.sym(k, 'CE' if up else 'PE') if k else None
            e = day.at(s, ct) if s else None
            if e is None:
                continue
            ob = day.bars(s)
            st = io.long_leg_exit(ob, e, ct, t_end, e - cfg.stop_rs / qty)
            w = ob[(ob.index >= ct) & (ob.index < t_end)]
            tl = e + cfg.target_r * cfg.stop_rs / qty
            h = w[w.High >= tl]
            tg = (max(tl, float(h.Open.iloc[0])), h.index[0]) if len(h) else None
            if st and (tg is None or st[1] <= tg[1]):
                xp, xt, why = st[0], st[1], 'Rs stop'
            elif tg:
                xp, xt, why = tg[0], tg[1], f'{cfg.target_r:g}R target'
            else:
                xp, xt, why = io.price_at_or_before(ob, t_end), t_end, 'time'
            gross = (xp - e) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
            trades.append(dict(date=d, entry_time=ct, exit_time=xt, side='long', exit_reason=why, symbol=s, qty=qty, orders=2,
                               entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                               net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
            n += 1
            lost += max(0.0, -gross)
            busy = xt + pd.Timedelta(minutes=1)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
