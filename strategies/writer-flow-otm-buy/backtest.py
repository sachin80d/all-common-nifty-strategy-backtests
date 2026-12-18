"""ATM option writing / buying flow ratio — NIFTY intraday OTM option buy.

Rules (defaults in strategy.json):
    Flow  : at each check (every CHECK_EVERY_MIN 15, FIRST_CHECK..LAST_CHECK 10:15-14:00), for the ATM strike ±
            STRIKES_EACH_SIDE (4), calls and puts, vs REF_TIME (09:20): OI up & price not up = writing, OI up &
            price up = buying, OI down & price up = covering, OI down & price not up = unwinding; |ΔOI| summed
            per bucket.
    Bias  : bullish if put writing > RATIO (1.25) × call writing, bearish the mirror; with REQUIRE_LONG_FLOW
            the long flow must agree by the same ratio (bull = call buying + put unwinding + call covering vs
            bear = put buying + call unwinding + put covering).
    Entry : the first agreeing check buys the first OTM call (bullish) / put (bearish), nearest expiry, LOTS (2).
    Stop  : max(entry − |delta| × SL_ATR_MULT (0.6) × ATR, MIN_SL_FRACTION (0.5) × entry); ATR = 14-day future
            ATR as of yesterday, delta Black-76 at entry. Target: entry + |delta| × TGT_ATR_MULT (1.2) × ATR books
            BOOK_PCT (50) % of the lots; the rest's stop moves to cost. EXIT_TIME 15:15. One trade a day.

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
from greeks import b76_delta, years_to        # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'atm_option_writing_flow_ratio_bias'
    ref_time: str = os.environ.get('REF_TIME', '09:20')
    first_check: str = os.environ.get('FIRST_CHECK', '10:15')
    last_check: str = os.environ.get('LAST_CHECK', '14:00')
    check_every_min: int = int(os.environ.get('CHECK_EVERY_MIN', 15))
    strikes_each_side: int = int(os.environ.get('STRIKES_EACH_SIDE', 4))
    ratio: float = float(os.environ.get('RATIO', 1.25))
    require_long_flow: bool = os.environ.get('REQUIRE_LONG_FLOW', '1') != '0'
    atr_n: int = int(os.environ.get('ATR_N', 14))
    sl_atr_mult: float = float(os.environ.get('SL_ATR_MULT', 0.6))
    min_sl_fraction: float = float(os.environ.get('MIN_SL_FRACTION', 0.5))
    tgt_atr_mult: float = float(os.environ.get('TGT_ATR_MULT', 1.2))
    book_pct: float = float(os.environ.get('BOOK_PCT', 50))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lots: int = int(os.environ.get('LOTS', 2))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def flows(day, oi, px, t_ref, ts, cfg):
    k = day.atm(ts)
    if k is None:
        return None, None
    r0, r1 = oi[oi.index < t_ref], oi[oi.index < ts]
    p0, p1 = px[px.index < t_ref], px[px.index < ts]
    if r0.empty or r1.empty:
        return None, None
    r0, r1, p0, p1 = r0.iloc[-1], r1.iloc[-1], p0.iloc[-1], p1.iloc[-1]
    f = {(t, b): 0.0 for t in ('CE', 'PE') for b in ('w', 'b', 'c', 'u')}
    for x in [s for s in day.strikes if abs(s - k) <= cfg.strikes_each_side * 50]:
        for t in ('CE', 'PE'):
            s = day.sym(x, t)
            if s not in r1.index or s not in p1.index:
                continue
            doi, dp = r1[s] - r0.get(s, np.nan), p1[s] - p0.get(s, np.nan)
            if not (np.isfinite(doi) and np.isfinite(dp)):
                continue
            b = ('b' if dp > 0 else 'w') if doi > 0 else ('c' if dp > 0 else 'u')
            f[(t, b)] += abs(doi)
    return k, f


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    dd = ta.daily(f1)
    atr = ta.atr(dd, cfg.atr_n)
    atr.index = atr.index.date
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok or 'OI' not in day.ch:
            continue
        oi = day.ch.pivot_table(index=day.ch.index, columns='symbol', values='OI').ffill()
        px = day.close.ffill()
        t_ref, t_end = pd.Timestamp(f'{d} {cfg.ref_time}'), pd.Timestamp(f'{d} {cfg.exit_time}')
        a = atr[[x for x in atr.index if x < d]]
        if a.empty:
            continue
        A = float(a.iloc[-1])
        for ts in pd.date_range(f'{d} {cfg.first_check}', f'{d} {cfg.last_check}', freq=f'{cfg.check_every_min}min'):
            k, f = flows(day, oi, px, t_ref, ts, cfg)
            if f is None:
                continue
            side = 1 if f[('PE', 'w')] > cfg.ratio * f[('CE', 'w')] else -1 if f[('CE', 'w')] > cfg.ratio * f[('PE', 'w')] else 0
            if side and cfg.require_long_flow:
                bull = f[('CE', 'b')] + f[('PE', 'u')] + f[('CE', 'c')]
                bear = f[('PE', 'b')] + f[('CE', 'u')] + f[('PE', 'c')]
                if not ((bull > cfg.ratio * bear) if side > 0 else (bear > cfg.ratio * bull)):
                    side = 0
            if not side:
                continue
            typ, kk = ('CE', k + 50) if side > 0 else ('PE', k - 50)
            s = day.sym(kk, typ)
            e = day.at(s, ts)
            F = day.fwd(ts)
            if e is None or F is None:
                break
            dl = abs(b76_delta(F, kk, years_to(ts, day.expiry), e, typ))
            dl = dl if np.isfinite(dl) else 0.4
            stop = max(e - dl * cfg.sl_atr_mult * A, cfg.min_sl_fraction * e)
            tgt = e + dl * cfg.tgt_atr_mult * A
            b = day.bars(s)
            qty1 = fc.lot(d, cfg.lot_mode)
            n_book = int(round(cfg.lots * cfg.book_pct / 100))
            st = io.long_leg_exit(b, e, ts, t_end, stop)
            w = b[(b.index > ts) & (b.index < t_end)]
            h = w[w.High >= tgt]
            tg = (max(tgt, float(h.Open.iloc[0])), h.index[0]) if len(h) else None
            legs = []
            if st and (tg is None or st[1] <= tg[1]):
                legs = [(cfg.lots, st[0], st[1], 'leg stop')]
            elif tg:
                legs = [(n_book, tg[0], tg[1], 'leg target')]
                st2 = io.long_leg_exit(b, e, tg[1] + pd.Timedelta(minutes=1), t_end, e)
                legs.append((cfg.lots - n_book,) + ((st2[0], st2[1], 'leg stop at cost') if st2 else (io.price_at_or_before(b, t_end), t_end, 'time')))
            else:
                legs = [(cfg.lots, io.price_at_or_before(b, t_end), t_end, 'time')]
            for n, xp, xt, why in legs:
                if n <= 0:
                    continue
                qty = qty1 * n
                gross = (xp - e) * qty
                brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
                trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='long', exit_reason=why, symbol=s, qty=qty, orders=2,
                                   entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip,
                                   brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
            break
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
