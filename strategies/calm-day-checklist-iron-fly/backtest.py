"""Regime-scored intraday iron fly — NIFTY weekly, on calm days only.

Rules (defaults in strategy.json):
    Gate 1 (previous session, 6 points): not an expiry day; India VIX close in [VIX_MIN 11, VIX_MAX 18]; VIX 1-day change <
            VIX_CHG_MAX_PCT (5) %; previous range / ATR(20) ≤ RANGE_ATR_MAX (1.2) or its close not in the top / bottom
            EXTREME_PCT (20) % of that range; previous close within EMA_BAND_PCT (1) % of its 20-day EMA; (expected gap,
            counted as a pass). ≥ 5 GREEN, 4 AMBER, ≤ 3 RED (no trade). Hard RED: expiry day, VIX > 21, VIX change > 10 %.
    Gate 2 (09:21, after the first 5-min candle, 8 points): |gap| < MAX_GAP_PCT (0.35) %; first-candle range / ATR(20) in
            [OR_ATR_MIN 0.1, OR_ATR_MAX 0.3]; body / range < BODY_MAX (0.45); close in the middle 25-75 % of the candle;
            |price − VWAP| < VWAP_BAND_PCT (0.1) %; price inside the previous day's range; the NIFTY-BANKNIFTY co-move and
            breadth points need data this repo does not have and count as passes. 7-8 full, 6 half, 4-5 re-score at
            RECHECK_TIME (09:30) needing ≥ 6, ≤ 3 skip. Hard skip: |gap| > 0.6 %, range / ATR > 0.4, body / range > 0.75,
            price outside yesterday's range.
    Entry : sell the ATM call and put of the nearest weekly, buy wings WING_MULT (0.875) × the ATM straddle away (nearest
            strikes). 1 lot; the source's 0.4 %-of-₹25 L sizing is left to the browser's lot-size check.
    Exits : the fly losing SL_PCT_OF_CREDIT (50) % of its credit, or making TARGET_PCT_OF_MAX (50) % (pos_options.walk);
            EXIT_TIME 15:15.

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
    name: str = 'regime_scored_intraday_iron_fly'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:21')
    recheck_time: str = os.environ.get('RECHECK_TIME', '09:30')
    wing_mult: float = float(os.environ.get('WING_MULT', 0.875))
    sl_pct_of_credit: float = float(os.environ.get('SL_PCT_OF_CREDIT', 50))
    target_pct_of_max: float = float(os.environ.get('TARGET_PCT_OF_MAX', 50))
    vix_min: float = float(os.environ.get('VIX_MIN', 11))
    vix_max: float = float(os.environ.get('VIX_MAX', 18))
    vix_chg_max_pct: float = float(os.environ.get('VIX_CHG_MAX_PCT', 5))
    vix_hard_max: float = float(os.environ.get('VIX_HARD_MAX', 21))
    vix_chg_hard_pct: float = float(os.environ.get('VIX_CHG_HARD_PCT', 10))
    range_atr_max: float = float(os.environ.get('RANGE_ATR_MAX', 1.2))
    extreme_pct: float = float(os.environ.get('EXTREME_PCT', 20))
    ema_band_pct: float = float(os.environ.get('EMA_BAND_PCT', 1.0))
    max_gap_pct: float = float(os.environ.get('MAX_GAP_PCT', 0.35))
    hard_gap_pct: float = float(os.environ.get('HARD_GAP_PCT', 0.6))
    or_atr_min: float = float(os.environ.get('OR_ATR_MIN', 0.1))
    or_atr_max: float = float(os.environ.get('OR_ATR_MAX', 0.3))
    hard_or_atr: float = float(os.environ.get('HARD_OR_ATR', 0.4))
    body_max: float = float(os.environ.get('BODY_MAX', 0.45))
    hard_body: float = float(os.environ.get('HARD_BODY', 0.75))
    vwap_band_pct: float = float(os.environ.get('VWAP_BAND_PCT', 0.1))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def gate2(g, vw, ts, p, A, cfg, gf):
    if g.empty:
        return -1
    o = float(g.Open.iloc[0])
    c5 = g[g.index < pd.Timestamp(f'{ts.date()} 09:20')]
    if c5.empty:
        return -1
    h, l, c, op = c5.High.max(), c5.Low.min(), float(c5.Close.iloc[-1]), float(c5.Open.iloc[0])
    rng = max(h - l, 1e-9)
    gap = abs(o / p.Close - 1) * 100
    px = float(g[g.index < ts].Close.iloc[-1])
    v = float(vw[vw.index < ts].iloc[-1])
    pfs = gf[gf.index < ts]
    if pfs.empty:
        return -1
    pf = float(pfs.Close.iloc[-1])                                   # the future against its own VWAP
    inside = p.Low <= px <= p.High
    if gap > cfg.hard_gap_pct or rng / A > cfg.hard_or_atr or abs(c - op) / rng > cfg.hard_body or not inside:
        return -1
    pts = sum(int(bool(x)) for x in (gap < cfg.max_gap_pct, cfg.or_atr_min <= rng / A <= cfg.or_atr_max, abs(c - op) / rng < cfg.body_max,
                                     0.25 <= (c - l) / rng <= 0.75, abs(pf / v - 1) * 100 < cfg.vwap_band_pct, inside)) + 2   # co-move, breadth: no data
    return int(pts)


def run_period(cfg, start, end):
    spot = fc.load('NIFTY')
    f1 = fc.load('NIFTY_F1')
    vix = fc.load('INDIAVIX')
    vc = vix.groupby(vix.index.date).Close.last()
    sd = ta.daily(spot)
    sd.index = sd.index.date
    atr20, ema20 = ta.atr(sd, 20), ta.ema(sd.Close, 20)
    vw = ta.vwap(f1)
    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        if not day.ok or day.dte == 0:
            continue
        prev = sd[sd.index < d]
        pv = vc[vc.index < d]
        if len(prev) < 21 or len(pv) < 2:
            continue
        p, v, v0 = prev.iloc[-1], pv.iloc[-1], pv.iloc[-2]
        A = atr20[prev.index[-1]]
        vch = abs(v / v0 - 1) * 100
        if v > cfg.vix_hard_max or vch > cfg.vix_chg_hard_pct:
            continue
        pos = (p.Close - p.Low) / max(p.High - p.Low, 1e-9) * 100
        g1 = 2 + sum(int(bool(x)) for x in (cfg.vix_min <= v <= cfg.vix_max, vch < cfg.vix_chg_max_pct,
                                            (p.High - p.Low) / A <= cfg.range_atr_max or cfg.extreme_pct < pos < 100 - cfg.extreme_pct,
                                            abs(p.Close / ema20[prev.index[-1]] - 1) * 100 <= cfg.ema_band_pct))   # + not-expiry + gap
        if g1 <= 3:
            continue
        g = spot[spot.index.date == d]
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        gf = f1[f1.index.date == d]
        s2 = gate2(g, vw, ts, p, A, cfg, gf)
        if 4 <= s2 <= 5:
            ts = pd.Timestamp(f'{d} {cfg.recheck_time}')
            s2 = gate2(g, vw, ts, p, A, cfg, gf)
            if s2 < 6:
                continue
        elif s2 < 6:
            continue
        k = day.atm(ts)
        if k is None:
            continue
        S = sum(day.at(day.sym(k, c), ts) or 0 for c in ('CE', 'PE'))
        wc = min(day.strikes, key=lambda x: abs(x - (k + cfg.wing_mult * S)))
        wp = min(day.strikes, key=lambda x: abs(x - (k - cfg.wing_mult * S)))
        legs = {'SC': (day.sym(k, 'CE'), -1), 'SP': (day.sym(k, 'PE'), -1), 'WC': (day.sym(wc, 'CE'), 1), 'WP': (day.sym(wp, 'PE'), 1)}
        entry = {n: day.at(s, ts) for n, (s, _) in legs.items()}
        if None in entry.values():
            continue
        credit = sum(-sg * entry[n] for n, (_, sg) in legs.items())
        r = po.walk(legs, entry, ts, pd.Timestamp(f'{d} {cfg.exit_time}'), stop_value=credit * (1 + cfg.sl_pct_of_credit / 100),
                    target_value=credit * (1 - cfg.target_pct_of_max / 100))
        if r is None:
            continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum(-sg * (entry[n] - r['exit_px'][n]) for n, (_, sg) in legs.items()) * qty
        sell = sum(entry[n] if sg < 0 else r['exit_px'][n] for n, (_, sg) in legs.items()) * qty
        buy = sum(r['exit_px'][n] if sg < 0 else entry[n] for n, (_, sg) in legs.items()) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=8, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='short', exit_reason=r['reason'], gate1=int(g1), gate2=s2,
                           qty=qty, orders=8, entry_px=round(credit, 2), exit_px=round(sum(-sg * r['exit_px'][n] for n, (_, sg) in legs.items()), 2),
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=65_000))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
