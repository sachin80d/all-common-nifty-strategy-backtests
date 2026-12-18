"""Daily OI build-up quadrant — NIFTY near-month futures, positional.

Rules (defaults in strategy.json):
    Signal: each session at its close, dP = near-month future close / previous close − 1 and
            dOI = futures OI of all listed months (NSE bhavcopy, end of day) / previous − 1:
            long build-up dP ≥ MIN_DP% and dOI ≥ MIN_DOI%; short build-up dP ≤ −MIN_DP% and dOI ≥ MIN_DOI%;
            short covering dP ≥ MIN_DP% and dOI ≤ −MIN_DOI%; long unwinding dP ≤ −MIN_DP% and dOI ≤ −MIN_DOI%.
    Entry : ENTRY_TIME (09:20) next session, when flat: long build-up → buy, short build-up → sell.
    Exit  : first of — stop ATR_MULT × ATR(ATR_N) points against entry (daily ATR as of the previous
            close; 1-min bars, fills at the stop or the worse open); the opposite quadrant at a
            session's close (short build-up / long unwinding for a long, long build-up / short
            covering for a short), from the session after entry; the close of the MAX_HOLD_DAYS-th session (entry = day 1); the
            close of the monthly expiry session ("expiry", as the source does).

Prices: the back-adjusted rolled future (fut_common.load_adjusted); dP uses F1's own closes.
Validation: about half the source's entry days match. Its total-OI series is its own (it sees
build-ups on days where the bhavcopy's all-month futures OI moved < 1%, e.g. 2025-10-16 / 10-21);
our 1-min futures archive has no OI, so the bhavcopy is the only source here.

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
import ta                                     # noqa: E402
from nse_fo_bhavcopy import load_day          # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'oi_buildup_daily_quadrant_index_futures'
    min_dp: float = float(os.environ.get('MIN_DP', 0.3))
    min_doi: float = float(os.environ.get('MIN_DOI', 2.0))
    max_hold_days: int = int(os.environ.get('MAX_HOLD_DAYS', 5))
    atr_n: int = int(os.environ.get('ATR_N', 14))
    atr_mult: float = float(os.environ.get('ATR_MULT', 1.0))
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def fut_oi(days):
    out = {}
    for d in days:
        b = load_day(d)
        if b is not None:
            out[d] = float(b[b.kind == 'FUT'].oi.sum())
    return pd.Series(out)


def run_period(cfg, start, end):
    m1, rolls = fc.load_adjusted()
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=60)) & (m1.index.date <= end + datetime.timedelta(days=10))]
    raw = fc.load('NIFTY_F1')
    d = ta.daily(m1)
    d.index = d.index.date
    d['atr'] = ta.atr(d, cfg.atr_n)
    rc = raw.groupby(raw.index.date).Close.last()
    oi = fut_oi(list(d.index))
    dp, doi = (rc / rc.shift() - 1) * 100, (oi / oi.shift() - 1) * 100
    q = pd.Series('', index=d.index)
    dp, doi = dp.reindex(d.index), doi.reindex(d.index)
    q[(dp >= cfg.min_dp) & (doi >= cfg.min_doi)] = 'long build-up'
    q[(dp <= -cfg.min_dp) & (doi >= cfg.min_doi)] = 'short build-up'
    q[(dp >= cfg.min_dp) & (doi <= -cfg.min_doi)] = 'short covering'
    q[(dp <= -cfg.min_dp) & (doi <= -cfg.min_doi)] = 'long unwinding'
    against = {1: ('short build-up', 'long unwinding'), -1: ('long build-up', 'short covering')}
    roll_set = set(rolls)
    days = [x for x in d.index if start <= x <= end]
    alld = list(d.index)
    by_day = {k: g for k, g in m1.groupby(m1.index.date)}
    trades, i = [], 0
    while i < len(days):
        sday = days[i]
        sig = q[sday]
        k = alld.index(sday)
        if sig not in ('long build-up', 'short build-up') or k + 1 >= len(alld):
            i += 1; continue
        eday = alld[k + 1]
        side = 1 if sig == 'long build-up' else -1
        bars = by_day.get(eday)
        t_e = pd.Timestamp(f'{eday} {cfg.entry_time}')
        if bars is None or not len(bars[bars.index >= t_e]):
            i += 1; continue
        epx = float(bars[bars.index >= t_e].Open.iloc[0])
        stop = epx - side * cfg.atr_mult * float(d.atr[sday])
        lot = fc.lot(eday, cfg.lot_mode)
        exit_row = None
        for h in range(cfg.max_hold_days):
            if k + 1 + h >= len(alld):
                break
            day = alld[k + 1 + h]
            b = by_day[day]
            b = b[b.index >= t_e] if day == eday else b
            hit = b[(b.Low <= stop) if side > 0 else (b.High >= stop)]
            if len(hit):
                o = float(hit.Open.iloc[0])
                exit_row = (hit.index[0], min(stop, o) if side > 0 else max(stop, o), 'stop'); break
            last_ts, last_px = b.index[-1] + pd.Timedelta(minutes=1), float(b.Close.iloc[-1])
            if h > 0 and q[day] in against[side]:        # the source does not exit on the entry session's own quadrant
                exit_row = (last_ts, last_px, f'opposite quadrant ({q[day]})'); break
            if day in roll_set:
                exit_row = (last_ts, last_px, 'expiry'); break
            if h == cfg.max_hold_days - 1:
                exit_row = (last_ts, last_px, f'{cfg.max_hold_days}-day exit')
        if exit_row is None:
            break
        xts, xpx, why = exit_row
        trades.append(fc.trade_row(CHARGES, bars[bars.index >= t_e].index[0], xts, side, epx, xpx, why, lot,
                                   signal_day=sday, dp=round(dp[sday], 3), doi=round(doi[sday], 3)))
        nxt = [j for j, x in enumerate(days) if x >= xts.date()]
        i = nxt[0] if nxt else len(days)          # the exit session's own close can signal the next trade
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
