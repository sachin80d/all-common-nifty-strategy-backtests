"""India VIX regime switch: option buys when calm, an OI support/resistance condor in panic, cash in extremes — NIFTY options.

Rules (defaults in strategy.json): yesterday's India VIX close: < B1 (13) complacent, B1..B2 (20) normal, B2..B3
(25) panic, ≥ 25 extreme. Size = BASE_LOTS (2) × 100 / 100 / PANIC_SIZE_PCT (50) / EXTREME_SIZE_PCT (20) % (whole lots; 0 = no trade).
When flat at ENTRY_TIME (09:20), on the nearest expiry with ≥ MIN_DTE (4) days (option buys: one that also outlives the HOLD_SESSIONS):
    complacent: Bollinger %B (BB_N 20 days, 2 std, yesterday's close) < BB_LOW (0.1) → buy the ATM call, > BB_HIGH (0.9) → the ATM put;
    normal    : yesterday's close > EMA(20) > EMA(50) → ATM call; close < EMA(20) < EMA(50) → ATM put;
    panic     : iron condor around the max put-OI strike (support) and max call-OI strike (resistance) (bar ending 09:20): sell the put
                SR_GAP (50) below support, buy WING (100) further; sell the call 50 above resistance, buy 100 further.
Stops on NIFTY_F1 (1-min) from the entry level, daily ATR(14) as of yesterday: complacent 1 ×, normal 1.5 ×, condor 2 × either way; the
options close at the next minute's open. Exits: option buys at EXIT_TIME (15:15) after HOLD_SESSIONS (3) sessions; the condor 15:15 on its
expiry day. (The source's normal-regime XGBoost model is replaced by the EMA rule, as the source does.)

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
    name: str = 'vix_regime_strategy_switch'
    b1: float = float(os.environ.get('B1', 13.0))
    b2: float = float(os.environ.get('B2', 20.0))
    b3: float = float(os.environ.get('B3', 25.0))
    base_lots: int = int(os.environ.get('BASE_LOTS', 2))
    panic_size_pct: float = float(os.environ.get('PANIC_SIZE_PCT', 50))
    extreme_size_pct: float = float(os.environ.get('EXTREME_SIZE_PCT', 20))
    bb_n: int = int(os.environ.get('BB_N', 20))
    bb_low: float = float(os.environ.get('BB_LOW', 0.1))
    bb_high: float = float(os.environ.get('BB_HIGH', 0.9))
    ema_fast: int = int(os.environ.get('EMA_FAST', 20))
    ema_slow: int = int(os.environ.get('EMA_SLOW', 50))
    atr_n: int = int(os.environ.get('ATR_N', 14))
    atr_mult_low: float = float(os.environ.get('ATR_MULT_LOW', 1.0))
    atr_mult_mid: float = float(os.environ.get('ATR_MULT_MID', 1.5))
    atr_mult_high: float = float(os.environ.get('ATR_MULT_HIGH', 2.0))
    sr_gap: int = int(os.environ.get('SR_GAP', 50))
    wing: int = int(os.environ.get('WING', 100))
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    hold_sessions: int = int(os.environ.get('HOLD_SESSIONS', 3))
    min_dte: int = int(os.environ.get('MIN_DTE', 4))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    dd = ta.daily(f1[f1.index.date <= end + datetime.timedelta(days=20)])
    dates = list(dd.index.date)
    mid, up, lo = ta.bbands(dd.Close, cfg.bb_n, 2.0)
    pb = (dd.Close - lo) / (up - lo)
    ef, es = ta.ema(dd.Close, cfg.ema_fast), ta.ema(dd.Close, cfg.ema_slow)
    atr = ta.atr(dd, cfg.atr_n)
    vix = fc.load('INDIAVIX')
    vc = vix.groupby(vix.index.date).Close.last()
    sess = io.sessions(start, end + datetime.timedelta(days=20))
    trades, free = [], None
    for d in [x for x in sess if x <= end]:
        if (free and d <= free) or d not in dates:
            continue
        pv = vc[vc.index < d]
        j = dates.index(d) - 1
        if pv.empty or j < cfg.ema_slow:
            continue
        v = pv.iloc[-1]
        reg = 'complacent' if v < cfg.b1 else 'normal' if v < cfg.b2 else 'panic' if v < cfg.b3 else 'extreme'
        lots = int(cfg.base_lots * {'complacent': 100, 'normal': 100, 'panic': cfg.panic_size_pct, 'extreme': cfg.extreme_size_pct}[reg] / 100)
        if reg == 'extreme' or lots <= 0:
            continue
        k = sess.index(d)
        if reg == 'panic':
            lab = next((l for l in io.labels_from(d) if ((io.last_session(l) or l) - d).days >= cfg.min_dte), None)
        else:
            if k + cfg.hold_sessions >= len(sess):
                break
            hold_end = sess[k + cfg.hold_sessions]
            lab = next((l for l in io.labels_from(d) if ((io.last_session(l) or l) - d).days >= cfg.min_dte and (io.last_session(l) or l) > hold_end), None)
        day = io.Day(d, label=lab) if lab else None
        if day is None or not day.ok:
            continue
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        g = f1[f1.index.date == d]
        fp, _ = fc.price_at(g, ts)
        if fp is None:
            continue
        a = atr.iloc[j]
        if reg == 'panic':
            tb = ts - pd.Timedelta(minutes=1)
            at = day.ch[day.ch.index == tb] if 'OI' in day.ch else day.ch.iloc[0:0]
            if at.empty:
                continue
            ce, pe = at[at.symbol.str.endswith('CE')], at[at.symbol.str.endswith('PE')]
            res = int(ce.symbol.iloc[int(np.argmax(ce.OI.values))][len(day.p):-2])
            sup = int(pe.symbol.iloc[int(np.argmax(pe.OI.values))][len(day.p):-2])
            ks = {'SP': (sup - cfg.sr_gap, 'PE', -1), 'LP': (sup - cfg.sr_gap - cfg.wing, 'PE', 1),
                  'SC': (res + cfg.sr_gap, 'CE', -1), 'LC': (res + cfg.sr_gap + cfg.wing, 'CE', 1)}
            legs = {key: (day.sym(min(day.strikes, key=lambda x: abs(x - kk)), t), sg) for key, (kk, t, sg) in ks.items()}
            band, t_end, side = cfg.atr_mult_high * a, pd.Timestamp(f'{day.expiry} {cfg.exit_time}'), 0
        else:
            if reg == 'complacent':
                side = 1 if pb.iloc[j] < cfg.bb_low else -1 if pb.iloc[j] > cfg.bb_high else 0
                band = cfg.atr_mult_low * a
            else:
                c = dd.Close.iloc[j]
                side = 1 if (c > ef.iloc[j] > es.iloc[j]) else -1 if (c < ef.iloc[j] < es.iloc[j]) else 0
                band = cfg.atr_mult_mid * a
            if not side:
                continue
            K = day.atm(ts)
            legs = {'L': (day.sym(K, 'CE' if side > 0 else 'PE'), 1)}
            t_end = pd.Timestamp(f'{hold_end} {cfg.exit_time}')
        ent = {key: day.at(s, ts) for key, (s, _) in legs.items()}
        if any(not x for x in ent.values()):
            continue
        out = None
        for x in [y for y in sess if d <= y <= t_end.date()]:
            gx = f1[f1.index.date == x]
            gx = gx[(gx.index >= ts) & (gx.index < (t_end if x == t_end.date() else pd.Timestamp(f'{x} 15:30')))]
            if side:
                hit = gx[(gx.Low <= fp - band) if side > 0 else (gx.High >= fp + band)]
            else:
                hit = gx[(gx.Low <= fp - band) | (gx.High >= fp + band)]
            if len(hit):
                out = (hit.index[0] + pd.Timedelta(minutes=1), 'ATR stop'); break
        out = out or (t_end, f'{cfg.hold_sessions} sessions' if side else 'expiry')
        xd = io.Day(out[0].date(), label=day.label) if out[0].date() != d else day
        xp = {}
        for key, (s, _) in legs.items():
            p = xd.at(s, out[0]) if out[1] == 'ATR stop' and xd.ok else None
            xp[key] = p if p is not None else (io.price_at_or_before(xd.bars(s), out[0]) if xd.ok else None)
        if any(v is None for v in xp.values()):
            continue
        qty = fc.lot(d, cfg.lot_mode) * lots
        gross = sum(sg * (xp[key] - ent[key]) for key, (_, sg) in legs.items()) * qty
        sell = sum((ent[key] if sg < 0 else xp[key]) for key, (_, sg) in legs.items()) * qty
        buy = sum((xp[key] if sg < 0 else ent[key]) for key, (_, sg) in legs.items()) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=2 * len(legs), qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=out[0], side='short' if reg == 'panic' else 'long', exit_reason=out[1], regime=reg,
                           lots=lots, qty=qty, orders=2 * len(legs), entry_px=round(sum(-sg * ent[k_] for k_, (_, sg) in legs.items()), 2),
                           exit_px=round(sum(-sg * xp[k_] for k_, (_, sg) in legs.items()), 2), gross_pnl=round(gross, 2), slippage=slip,
                           brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2),
                           margin=round(65_000 * lots) if reg == 'panic' else round(sum(ent.values()) * qty)))
        free = out[0].date()
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
