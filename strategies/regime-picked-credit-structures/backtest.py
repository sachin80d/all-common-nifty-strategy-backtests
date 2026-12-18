"""Regime-driven weekly credit spread: put spread in an uptrend, call spread in a downtrend, condor in a scored range — NIFTY options.

Rules (defaults in strategy.json):
    Gate  : India VIX rank (previous close vs the previous IVR_LOOKBACK 252 closes, 0-100) < IV_RANK_FLOOR (20) → no trade.
    Regime: daily ADX(ADX_N 14) of NIFTY_F1 as of the previous close > ADX_TREND (20) → TREND, direction = daily Supertrend(ST_PERIOD
            10, ST_MULT 3); else RANGE.
    Entry : when flat, at ENTRY_TIME (15:15) on the nearest weekly with MIN_DTE..MAX_DTE (5..9) calendar days left: TREND up → bull put
            spread, down → bear call spread; RANGE with range score ≥ RANGE_SCORE_TH (60) → iron condor; else nothing. Range score = mean
            of: max-pain proximity (100 with the forward on max pain, 0 at MP_BAND_PCT 2 % away), PCR balance (OI; 100 at 1, 0 at 1 ±
            PCR_BAND 0.5), concentration (% of all OI within CONC_STRIKES 5 strikes of ATM × CONC_SCALE 2, ≤ 100) — from the chain's OI on
            the bar ending at 15:15.
    Strike: the OTM option with |delta| nearest SHORT_DELTA (0.175) among those with 2|delta| ≤ MAX_POT (0.35), not an OI wall (OI ≥
            WALL_K 2.5 × the median OI of the WALL_STRIKES 5 strikes either side) nor within NEAR_WALL_STRIKES (0) of one; the long
            WIDTH_STRIKES (4) strikes further out. 1 lot each. Black-76 deltas on the parity forward.
    Exits : target TP_PCT (50) % of the credit; stop when the loss reaches SL_PCT (100) % of it (each minute's open value, pos_options.walk
            on_opens); else EXIT_TIME (15:15) MIN_DTE_EXIT (1) session before the expiry.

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
from greeks import b76_delta, years_to        # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'regime_driven_credit_spread_supertrend_adx_ivrank'
    entry_time: str = os.environ.get('ENTRY_TIME', '15:15')
    min_dte: int = int(os.environ.get('MIN_DTE', 5))
    max_dte: int = int(os.environ.get('MAX_DTE', 9))
    iv_rank_floor: float = float(os.environ.get('IV_RANK_FLOOR', 20))
    ivr_lookback: int = int(os.environ.get('IVR_LOOKBACK', 252))
    adx_n: int = int(os.environ.get('ADX_N', 14))
    adx_trend: float = float(os.environ.get('ADX_TREND', 20))
    st_period: int = int(os.environ.get('ST_PERIOD', 10))
    st_mult: float = float(os.environ.get('ST_MULT', 3.0))
    range_score_th: float = float(os.environ.get('RANGE_SCORE_TH', 60))
    mp_band_pct: float = float(os.environ.get('MP_BAND_PCT', 2.0))
    pcr_band: float = float(os.environ.get('PCR_BAND', 0.5))
    conc_strikes: int = int(os.environ.get('CONC_STRIKES', 5))
    conc_scale: float = float(os.environ.get('CONC_SCALE', 2.0))
    short_delta: float = float(os.environ.get('SHORT_DELTA', 0.175))
    max_pot: float = float(os.environ.get('MAX_POT', 0.35))
    wall_k: float = float(os.environ.get('WALL_K', 2.5))
    near_wall_strikes: int = int(os.environ.get('NEAR_WALL_STRIKES', 0))
    wall_strikes: int = int(os.environ.get('WALL_STRIKES', 5))
    width_strikes: int = int(os.environ.get('WIDTH_STRIKES', 4))
    tp_pct: float = float(os.environ.get('TP_PCT', 50))
    sl_pct: float = float(os.environ.get('SL_PCT', 100))
    min_dte_exit: int = int(os.environ.get('MIN_DTE_EXIT', 1))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def pick_short(cfg, day, ts, F, typ, oi):
    tb = ts - pd.Timedelta(minutes=1)
    row = day.close.loc[tb]
    T = years_to(ts, day.expiry)
    ks = day.strikes
    o = np.array([oi.get(day.sym(k, typ), 0.0) for k in ks])
    walls = set()
    for i in range(len(ks)):
        nb = np.r_[o[max(0, i - cfg.wall_strikes):i], o[i + 1:i + 1 + cfg.wall_strikes]]
        if len(nb) and o[i] >= cfg.wall_k * np.median(nb) and o[i] > 0:
            walls.add(i)
    best = None
    for i, k in enumerate(ks):
        if (typ == 'CE' and k <= F) or (typ == 'PE' and k >= F):
            continue
        if any(abs(i - w) <= cfg.near_wall_strikes for w in walls):
            continue
        px = row.get(day.sym(k, typ), np.nan)
        if not np.isfinite(px):
            continue
        dl = abs(b76_delta(F, k, T, px, typ))
        if np.isfinite(dl) and 2 * dl <= cfg.max_pot and (best is None or abs(dl - cfg.short_delta) < best[0]):
            best = (abs(dl - cfg.short_delta), i)
    if best is None:
        return None
    i = best[1]
    j = i + cfg.width_strikes if typ == 'CE' else i - cfg.width_strikes
    return (ks[i], ks[j]) if 0 <= j < len(ks) else None


def range_score(cfg, day, F, oi):
    ks = day.strikes
    ce = np.array([oi.get(day.sym(k, 'CE'), 0.0) for k in ks])
    pe = np.array([oi.get(day.sym(k, 'PE'), 0.0) for k in ks])
    if ce.sum() <= 0 or pe.sum() <= 0:
        return 0.0
    kk = np.array(ks, float)
    pain = [(np.maximum(0, x - kk) * ce).sum() + (np.maximum(0, kk - x) * pe).sum() for x in kk]
    mp = kk[int(np.argmin(pain))]
    a = max(0.0, 100 * (1 - abs(F / mp - 1) * 100 / cfg.mp_band_pct))
    b = max(0.0, 100 * (1 - abs(pe.sum() / ce.sum() - 1) / cfg.pcr_band))
    i = int(np.argmin(np.abs(kk - F)))
    near = slice(max(0, i - cfg.conc_strikes), i + cfg.conc_strikes + 1)
    c = min(100.0, 100 * (ce[near].sum() + pe[near].sum()) / (ce.sum() + pe.sum()) * cfg.conc_scale)
    return (a + b + c) / 3


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    dd = ta.daily(f1[f1.index.date <= end])
    adx = ta.adx(dd, cfg.adx_n)[0]
    st, _ = ta.supertrend(dd, cfg.st_period, cfg.st_mult)
    dates = list(dd.index.date)
    vix = fc.load('INDIAVIX')
    vc = vix.groupby(vix.index.date).Close.last()
    sess = io.sessions(start, end + datetime.timedelta(days=15))
    trades, free = [], pd.Timestamp(f'{start} 00:00')
    for d in [x for x in sess if x <= end]:
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        if ts <= free or d not in dates:
            continue
        pv = vc[vc.index < d]
        if len(pv) < 20:
            continue
        hist = pv.iloc[-cfg.ivr_lookback - 1:-1]
        if 100 * float((hist < pv.iloc[-1]).mean()) < cfg.iv_rank_floor:
            continue
        j = dates.index(d) - 1
        lab = next((l for l in io.labels_from(d) if cfg.min_dte <= ((io.last_session(l) or l) - d).days <= cfg.max_dte), None)
        if lab is None:
            continue
        day = io.Day(d, label=lab)
        if not day.ok or 'OI' not in day.ch:
            continue
        F = day.fwd(ts)
        tb = ts - pd.Timedelta(minutes=1)
        if F is None or tb not in day.close.index:
            continue
        at = day.ch[day.ch.index == tb]
        oi = dict(zip(at.symbol, at.OI.astype(float)))
        if adx.iloc[j] > cfg.adx_trend:
            sides = ['PE'] if st.iloc[j] > 0 else ['CE']
        elif range_score(cfg, day, F, oi) >= cfg.range_score_th:
            sides = ['PE', 'CE']
        else:
            continue
        legs, ent = {}, {}
        for typ in sides:
            pk = pick_short(cfg, day, ts, F, typ, oi)
            if pk is None:
                break
            for key, k, sgn in ((f'S{typ}', pk[0], -1), (f'L{typ}', pk[1], 1)):
                legs[key] = (day.sym(k, typ), sgn)
                ent[key] = day.at(day.sym(k, typ), ts)
        if len(legs) != 2 * len(sides) or any(not v for v in ent.values()):
            continue
        credit = sum(-sgn * ent[k] for k, (_, sgn) in legs.items())
        if credit <= 0:
            continue
        xs = [x for x in sess if x < day.expiry]
        xd = xs[-cfg.min_dte_exit] if len(xs) >= cfg.min_dte_exit else d
        t_end = pd.Timestamp(f'{xd} {cfg.exit_time}')
        if t_end <= ts:
            continue
        r = po.walk(legs, ent, ts, t_end, stop_value=(1 + cfg.sl_pct / 100) * credit, target_value=(1 - cfg.tp_pct / 100) * credit,
                    time_reason='pre-expiry exit', on_opens=True)
        if r is None:
            continue
        x = r['exit_px']
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum(sgn * (x[k] - ent[k]) for k, (_, sgn) in legs.items()) * qty
        sell = sum((ent[k] if sgn < 0 else x[k]) for k, (_, sgn) in legs.items()) * qty
        buy = sum((x[k] if sgn < 0 else ent[k]) for k, (_, sgn) in legs.items()) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=2 * len(legs), qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='short',
                           exit_reason=r['reason'], structure={1: 'bull put' if sides == ['PE'] else 'bear call', 2: 'iron condor'}[len(sides)],
                           qty=qty, orders=2 * len(legs), entry_px=round(credit, 2), exit_px=round(sum(-sgn * x[k] for k, (_, sgn) in legs.items()), 2),
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2),
                           margin=65_000 if len(sides) == 1 else 100_000))
        free = r['exit_ts']
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
