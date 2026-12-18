"""Bollinger squeeze expansion with stacked EMAs, RSI band and volume → buy the ATM option; exits on the future — NIFTY weekly options.

Rules (defaults in strategy.json): 5-min session-anchored bars of the back-adjusted rolled future, continuous
(WARMUP_DAYS 10), bar volume = summed 1-min quantity; Bollinger(BB_LEN 20, BB_STD 2), bandwidth = (upper − lower) / middle; EMA 9/20/50;
Wilder RSI(14), ATR(14). Squeeze = a bar whose bandwidth is below the SQUEEZE_PCT (30) percentile of the SQUEEZE_BARS (40) bars ending at
it, within the SQUEEZE_RECENT (4) bars before the signal bar. Call: high > the prior bar's upper band, open ≥ the prior middle, EMA9 > 20
> 50, RSI_CALL_LO..HI (54..75), volume > the previous VOL_BARS (20) bars' average. Put mirrors (RSI 25..46). Buy 1 lot of the ATM call /
put (nearest weekly, strike nearest the parity forward) at the signal bar's close, ENTRY_FROM..LAST_ENTRY (09:30..14:45). Exits on the
future (1-min): target TGT_ATR (0.5) × ATR in favour from its price at entry, stop SL_ATR (0.25) × ATR against; the option is sold at the
next minute's open (its last print if none); EXIT_TIME 15:15. One trade at a time, ≤ MAX_TRADES (3) a session.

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
    name: str = 'bollinger_squeeze_expansion_ema_stack_option_buy'
    bb_len: int = int(os.environ.get('BB_LEN', 20))
    bb_std: float = float(os.environ.get('BB_STD', 2.0))
    squeeze_pct: float = float(os.environ.get('SQUEEZE_PCT', 30))
    squeeze_bars: int = int(os.environ.get('SQUEEZE_BARS', 40))
    squeeze_recent: int = int(os.environ.get('SQUEEZE_RECENT', 4))
    rsi_call_lo: float = float(os.environ.get('RSI_CALL_LO', 54))
    rsi_call_hi: float = float(os.environ.get('RSI_CALL_HI', 75))
    rsi_put_lo: float = float(os.environ.get('RSI_PUT_LO', 25))
    rsi_put_hi: float = float(os.environ.get('RSI_PUT_HI', 46))
    vol_bars: int = int(os.environ.get('VOL_BARS', 20))
    tgt_atr: float = float(os.environ.get('TGT_ATR', 0.5))
    sl_atr: float = float(os.environ.get('SL_ATR', 0.25))
    entry_from: str = os.environ.get('ENTRY_FROM', '09:30')
    last_entry: str = os.environ.get('LAST_ENTRY', '14:45')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    max_trades: int = int(os.environ.get('MAX_TRADES', 3))
    warmup_days: int = int(os.environ.get('WARMUP_DAYS', 10))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1, _ = fc.load_adjusted()
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=cfg.warmup_days * 2)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, 5)
    c = b.Close
    mid, up, lo = ta.bbands(c, cfg.bb_len, cfg.bb_std)
    bw = (up - lo) / mid
    pct = bw.rolling(cfg.squeeze_bars).quantile(cfg.squeeze_pct / 100)
    sq = (bw < pct).astype(int)
    recent = sq.shift(1).rolling(cfg.squeeze_recent).max() > 0
    e9, e20, e50 = ta.ema(c, 9), ta.ema(c, 20), ta.ema(c, 50)
    rsi, atr = ta.rsi(c, 14), ta.atr(b, 14)
    vok = b.Volume > b.Volume.rolling(cfg.vol_bars).mean().shift()
    call = recent & (b.High > up.shift()) & (b.Open >= mid.shift()) & (e9 > e20) & (e20 > e50) & rsi.between(cfg.rsi_call_lo, cfg.rsi_call_hi) & vok
    put = recent & (b.Low < lo.shift()) & (b.Open <= mid.shift()) & (e9 < e20) & (e20 < e50) & rsi.between(cfg.rsi_put_lo, cfg.rsi_put_hi) & vok
    trades = []
    for d, idx in b.groupby(b.index.date).indices.items():
        if d < start:
            continue
        cand = [i for i in idx if (call.iloc[i] or put.iloc[i])
                and pd.Timestamp(f'{d} {cfg.entry_from}') <= b.close_ts.iloc[i] <= pd.Timestamp(f'{d} {cfg.last_entry}')]
        if not cand:
            continue
        day = io.Day(d)
        if not day.ok:
            continue
        g = m1[m1.index.date == d]
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        free, n = None, 0
        for i in cand:
            ct = b.close_ts.iloc[i]
            if (free and ct < free) or n >= cfg.max_trades:
                continue
            side = 1 if call.iloc[i] else -1
            K = day.atm(ct)
            fp, ft = fc.price_at(g, ct)
            if K is None or fp is None:
                continue
            s = day.sym(K, 'CE' if side > 0 else 'PE')
            e = day.at(s, ct)
            if not e:
                continue
            a = atr.iloc[i]
            xt, _, why = fc.exit_scan(g, ft, side, fp - side * cfg.sl_atr * a, fp + side * cfg.tgt_atr * a, t_end, 'ATR stop', 'ATR target', 'time')
            if why != 'time':
                xt = min(xt + pd.Timedelta(minutes=1), t_end)
            bb = day.bars(s)
            x = day.at(s, xt) if xt < t_end else io.price_at_or_before(bb, t_end)
            if x is None or xt >= t_end:
                x = io.price_at_or_before(bb, min(xt, t_end))
            if x is None:
                continue
            qty = fc.lot(d, cfg.lot_mode)
            gross = (x - e) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=x * qty, buy=e * qty, orders=2, qty=qty)
            trades.append(dict(date=d, entry_time=ct, exit_time=xt, side='long', exit_reason=why, symbol=s, qty=qty, orders=2,
                               entry_px=round(e, 2), exit_px=round(x, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                               taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
            n += 1
            free = xt + pd.Timedelta(seconds=1)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
