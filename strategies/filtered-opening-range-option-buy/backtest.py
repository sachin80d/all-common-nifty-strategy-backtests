"""Filtered 30-minute ORB option buy — NIFTY intraday, one call or put a day.

Rules (defaults in strategy.json; spot = the near-month future, as the source):
    Range : 09:15-OR_END (09:45) high / low of NIFTY_F1. Skip the day if it is a Union Budget day
            (EVENT_DAYS; RBI / election dates are not in this repo), |open gap| > MAX_GAP_PCT (1%),
            or the ATM IV rank (09:45 samples, IVR_WINDOW 252, ≥ IVR_MIN_SAMPLES 20) > MAX_IV_RANK (80).
            OR-width and VIX-band filters are named by the source without values, so not applied.
    Signal: first 5-min close OR_END..LAST_ENTRY (13:30) above OR high + BUFFER (5) → call, below
            OR low − BUFFER → put; if that close is > CHASE_PCT (0.3) % beyond the OR level, no trade.
    Strike: nearest expiry with ≥ MIN_DTE (2) days; strikes ATM ± STRIKES_AROUND (6) on that side
            with |delta| 0.45-0.72, IV ≤ previous VIX close + IV_OVER_VIX (3), 2-hour theta ≤
            THETA_2H_PCT (8) % of premium; best reward/risk = |delta| × distance to target /
            min(premium × PREMIUM_SL_PCT %, |delta| × distance to OR mid), bought if ≥ MIN_RR (1).
            Greeks are Black-76 on the parity forward from the option's own price.
    Exits : the future back to the OR midpoint, or the premium down PREMIUM_SL_PCT (35) %; target:
            the future at the OR level ± one OR width; trail: once the option is up 1R (R = 35 % of
            the premium), its stop goes to cost, then trails 1R below its best price; EXIT_TIME 15:15.
            Future-based exits sell the option at the next minute's open; option stops fill at the
            stop or the worse open.

    python backtest.py 2021-10-01 2026-09-30
"""
import datetime
import math
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import intra_options as io                    # noqa: E402
from greeks import _b76, b76_delta, b76_iv, years_to   # noqa: E402
from costs import strategy_charges, trade_costs        # noqa: E402

CHARGES = strategy_charges(HERE)
BUDGET_DAYS = {datetime.date(*x) for x in [(2022, 2, 1), (2023, 2, 1), (2024, 2, 1), (2024, 7, 23), (2025, 2, 1), (2026, 2, 1)]}


@dataclass
class Config:
    name: str = 'orb_option_buying_30min_filtered'
    or_end: str = os.environ.get('OR_END', '09:45')
    last_entry: str = os.environ.get('LAST_ENTRY', '13:30')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    buffer: float = float(os.environ.get('BUFFER', 5))
    chase_pct: float = float(os.environ.get('CHASE_PCT', 0.3))
    max_gap_pct: float = float(os.environ.get('MAX_GAP_PCT', 1.0))
    max_iv_rank: float = float(os.environ.get('MAX_IV_RANK', 80))
    ivr_window: int = int(os.environ.get('IVR_WINDOW', 252))
    ivr_min_samples: int = int(os.environ.get('IVR_MIN_SAMPLES', 20))
    min_dte: int = int(os.environ.get('MIN_DTE', 2))
    iv_over_vix: float = float(os.environ.get('IV_OVER_VIX', 3.0))
    theta_2h_pct: float = float(os.environ.get('THETA_2H_PCT', 8.0))
    session_hours: float = float(os.environ.get('SESSION_HOURS', 6.25))
    premium_sl_pct: float = float(os.environ.get('PREMIUM_SL_PCT', 35))
    min_rr: float = float(os.environ.get('MIN_RR', 1.0))
    strikes_around: int = int(os.environ.get('STRIKES_AROUND', 6))
    delta_lo: float = 0.45
    delta_hi: float = 0.72
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def theta_day(F, K, T, iv, typ):
    return _b76(F, K, T, iv, typ)[0] - _b76(F, K, max(T - 1 / 365, 1e-6), iv, typ)[0]


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    vix = fc.load('INDIAVIX')
    vix_close = vix.groupby(vix.index.date).Close.last()
    fclose = f1.groupby(f1.index.date).Close.last()
    t_or = datetime.time.fromisoformat(cfg.or_end)
    ivs, trades, skips = [], [], {}

    def skip(w):
        skips[w] = skips.get(w, 0) + 1

    for d in io.sessions(start - datetime.timedelta(days=400), end):
        fb = f1[f1.index.date == d]
        if len(fb) < 60:
            continue
        day = io.Day(d, min_dte=cfg.min_dte)
        if not day.ok:
            skip('no chain'); continue
        ts_or = pd.Timestamp.combine(d, t_or)
        F = day.fwd(ts_or)
        k0 = day.atm(ts_or)
        T0 = years_to(ts_or, day.expiry)
        iv_atm = np.nan
        if F and k0:
            ce, pe = day.at(day.sym(k0, 'CE'), ts_or, 'Close'), day.at(day.sym(k0, 'PE'), ts_or, 'Close')
            v = [b76_iv(F, k0, T0, p, t) for p, t in ((ce, 'CE'), (pe, 'PE')) if p]
            v = [x for x in v if x and np.isfinite(x)]
            iv_atm = float(np.mean(v)) if v else np.nan
        hist = [x for x in ivs[-cfg.ivr_window:] if np.isfinite(x)]
        ivs.append(iv_atm)
        if d < start:
            continue
        if d in BUDGET_DAYS:
            skip('event day'); continue
        prev = fclose[fclose.index < d]
        if not len(prev):
            continue
        if abs(fb.Open.iloc[0] / prev.iloc[-1] - 1) * 100 > cfg.max_gap_pct:
            skip('gap'); continue
        if len(hist) >= cfg.ivr_min_samples and np.isfinite(iv_atm) and max(hist) > min(hist):
            if (iv_atm - min(hist)) / (max(hist) - min(hist)) * 100 > cfg.max_iv_rank:
                skip('iv rank'); continue
        orb = fb[fb.index < ts_or]
        oh, ol = orb.High.max(), orb.Low.min()
        mid, width = (oh + ol) / 2, oh - ol
        b5 = fc.session_bars(fb, 5)
        b5 = b5[(b5.close_ts > ts_or) & (b5.close_ts <= pd.Timestamp(f'{d} {cfg.last_entry}'))]
        sig = None
        for _, r in b5.iterrows():
            if r.Close > oh + cfg.buffer:
                sig = ('CE', r.close_ts, r.Close, oh); break
            if r.Close < ol - cfg.buffer:
                sig = ('PE', r.close_ts, r.Close, ol); break
        if sig is None:
            skip('no breakout'); continue
        typ, ts, c, lvl = sig
        if abs(c / lvl - 1) * 100 > cfg.chase_pct:
            skip('chase'); continue
        Fe = day.fwd(ts)
        ka = day.atm(ts)
        vp = vix_close[vix_close.index < d]
        if Fe is None or ka is None or not len(vp):
            skip('no forward'); continue
        T = years_to(ts, day.expiry)
        tgt = lvl + width if typ == 'CE' else lvl - width
        i = day.strikes.index(ka)
        best = None
        for k in day.strikes[max(0, i - cfg.strikes_around): i + cfg.strikes_around + 1]:
            p = day.at(day.sym(k, typ), ts)
            if not p or p <= 0:
                continue
            dl = b76_delta(Fe, k, T, p, typ)
            iv = b76_iv(Fe, k, T, p, typ)
            if not (np.isfinite(dl) and iv and np.isfinite(iv)):
                continue
            if not cfg.delta_lo <= abs(dl) <= cfg.delta_hi or iv * 100 > vp.iloc[-1] + cfg.iv_over_vix:
                continue
            th2 = abs(theta_day(Fe, k, T, iv, typ)) * 2 / cfg.session_hours
            if th2 > p * cfg.theta_2h_pct / 100:
                continue
            rr = abs(dl) * abs(tgt - c) / max(1e-9, min(p * cfg.premium_sl_pct / 100, abs(dl) * abs(c - mid)))
            if best is None or rr > best[0]:
                best = (rr, k, p)
        if best is None or best[0] < cfg.min_rr:
            skip('no strike passes filters'); continue
        _, k, e = best
        s = day.sym(k, typ)
        ob = day.bars(s)
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        R = e * cfg.premium_sl_pct / 100
        stop, peak = e - R, e
        fw = fb[(fb.index >= ts) & (fb.index < t_end)]
        ow = ob[(ob.index >= ts) & (ob.index < t_end)]
        exit_ = None
        for t in fw.index:
            fr = fw.loc[t]
            if t in ow.index:
                o = ow.loc[t]
                if o.Low <= stop:
                    exit_ = (t, min(stop, float(o.Open)), 'premium stop' if stop < e else 'trail'); break
                peak = max(peak, float(o.High))
                if peak >= e + R:
                    new = max(e, peak - R)
                    if new > stop:
                        stop = new
                        if o.Low <= stop:
                            exit_ = (t, stop, 'trail'); break
            back = fr.Low <= mid if typ == 'CE' else fr.High >= mid
            hit = fr.High >= tgt if typ == 'CE' else fr.Low <= tgt
            if back or hit:
                nx = t + pd.Timedelta(minutes=1)
                px = io.price_at_or_before(ob, nx) if nx < t_end else io.price_at_or_before(ob, t_end)
                exit_ = (nx, px, 'spot back to OR mid' if back else 'spot target'); break
        if exit_ is None:
            exit_ = (t_end, io.price_at_or_before(ob, t_end), 'time')
        xt, xp, why = exit_
        if xp is None:
            skip('no exit price'); continue
        qty = fc.lot(d, cfg.lot_mode)
        gross = (xp - e) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='long', exit_reason=why, symbol=s, qty=qty, orders=2,
                           entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip,
                           brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
    if skips:
        print('  skipped:', skips)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
