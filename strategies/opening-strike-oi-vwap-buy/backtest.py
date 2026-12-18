"""Opening-strike change-PCR with a VWAP candle — NIFTY intraday ATM option buy.

Rules (defaults in strategy.json):
    PCR   : the opening strike = ATM at the first chain bar, fixed for the day; change PCR = Σ put OI change / Σ call OI
            change over it ± STRIKE_WINDOW (3) strikes, change = OI now − OI at the open; invalid while the call change ≤ 0.
    Candle: BAR_MIN (5) candles of NIFTY_F1, session VWAP, ATR(ATR_N 14); "at VWAP" = |close − VWAP| ≤ VWAP_ATR_BUFFER
            (0.5) × ATR, or the candle's range touches VWAP ± that band.
    Entry : on a candle close FIRST_ENTRY..LAST_ENTRY (09:30-14:30): PCR > PCR_BULL (1.2), green, at VWAP, close > VWAP →
            buy the ATM call; PCR < PCR_BEAR (0.8), red, at VWAP, close < VWAP → the ATM put. Nearest expiry not expiring
            today, 1 lot, one position at a time; MIN_BARS (3) candles of the day first.
    Stop  : SL_POINTS (20) below entry (1R); at +2R it moves to +1R, at +3R to +2R, and so on. EXIT_TIME 15:15.
    Re-entry: only on the opposite signal (ALLOW_REPEAT off).

Validation: the source stamps entries a second or two before the candle's end (e.g. 10:09:58 for the 10:10 close), so
keyed on the minute none match; shifted one minute, 151 of its 269 match (correlation 0.97).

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
    name: str = 'opening_strike_change_pcr_vwap_option_buy'
    strike_window: int = int(os.environ.get('STRIKE_WINDOW', 3))
    pcr_bull: float = float(os.environ.get('PCR_BULL', 1.2))
    pcr_bear: float = float(os.environ.get('PCR_BEAR', 0.8))
    bar_min: int = int(os.environ.get('BAR_MIN', 5))
    atr_n: int = int(os.environ.get('ATR_N', 14))
    min_bars: int = int(os.environ.get('MIN_BARS', 3))
    vwap_atr_buffer: float = float(os.environ.get('VWAP_ATR_BUFFER', 0.5))
    sl_points: float = float(os.environ.get('SL_POINTS', 20))
    allow_repeat: bool = os.environ.get('ALLOW_REPEAT', '0') == '1'
    first_entry: str = os.environ.get('FIRST_ENTRY', '09:30')
    last_entry: str = os.environ.get('LAST_ENTRY', '14:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def ladder_exit(b, e, ts, t_end, R):
    """Long option: stop e − R; after +2R the stop is +1R, after +3R +2R, … (worst case within a bar)."""
    stop = e - R
    w = b[(b.index >= ts) & (b.index < t_end)]
    for t, o, h, l in zip(w.index, w.Open, w.High, w.Low):
        if l <= stop:
            return (stop if t == ts else min(stop, o)), t, 'trail stop' if stop > e - R else 'stop'
        steps = int((h - e) // R)
        if steps >= 2:
            new = e + (steps - 1) * R
            if new > stop:
                stop = new
                if l <= stop:
                    return stop, t, 'trail stop'
    return io.price_at_or_before(b, t_end), t_end, 'time'


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    f1 = f1[(f1.index.date >= start - datetime.timedelta(days=10)) & (f1.index.date <= end)]
    b5 = fc.session_bars(f1, cfg.bar_min)
    b5['atr'] = ta.atr(b5, cfg.atr_n)
    vw = ta.vwap(f1)
    t0, t1 = datetime.time.fromisoformat(cfg.first_entry), datetime.time.fromisoformat(cfg.last_entry)
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d, min_dte=1)
        if not day.ok or 'OI' not in day.ch:
            continue
        oi = day.ch.pivot_table(index=day.ch.index, columns='symbol', values='OI').ffill()
        k0 = day.atm(day.close.index[0] + pd.Timedelta(minutes=1))
        if k0 is None:
            continue
        ks = [x for x in day.strikes if abs(x - k0) <= cfg.strike_window * 50]
        ce, pe = [day.sym(x, 'CE') for x in ks if day.sym(x, 'CE') in oi], [day.sym(x, 'PE') for x in ks if day.sym(x, 'PE') in oi]
        ref = oi.iloc[0]
        bd = b5[b5.index.date == d]
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        qty = fc.lot(d, cfg.lot_mode)
        busy, last_side = None, None
        for n, (t, r) in enumerate(bd.iterrows()):
            ct = r.close_ts
            if n + 1 < cfg.min_bars or not t0 <= ct.time() <= t1 or (busy is not None and ct < busy):
                continue
            row = oi[oi.index < ct]
            if row.empty:
                continue
            row = row.iloc[-1]
            dc = float(np.nansum([row[x] - ref.get(x, np.nan) for x in ce]))
            dp = float(np.nansum([row[x] - ref.get(x, np.nan) for x in pe]))
            if dc <= 0:
                continue
            pcr = dp / dc
            v = float(vw[vw.index < ct].iloc[-1])
            band = cfg.vwap_atr_buffer * r.atr
            at = abs(r.Close - v) <= band or (r.Low <= v + band and r.High >= v - band)
            side = 1 if (pcr > cfg.pcr_bull and r.Close > r.Open and at and r.Close > v) else \
                -1 if (pcr < cfg.pcr_bear and r.Close < r.Open and at and r.Close < v) else 0
            if not side or (not cfg.allow_repeat and side == last_side):
                continue
            k = day.atm(ct)
            s = day.sym(k, 'CE' if side > 0 else 'PE') if k else None
            e = day.at(s, ct) if s else None
            if e is None:
                continue
            xp, xt, why = ladder_exit(day.bars(s), e, ct, t_end, cfg.sl_points)
            gross = (xp - e) * qty
            brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
            trades.append(dict(date=d, entry_time=ct, exit_time=xt, side='long', exit_reason=why, symbol=s, qty=qty, orders=2,
                               entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                               taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
            busy, last_side = xt + pd.Timedelta(minutes=1), side
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
