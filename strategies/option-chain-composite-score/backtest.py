"""Option-chain multi-factor bias score — NIFTY intraday: option buys on a strong score, credit spreads when neutral.

Rules (defaults in strategy.json):
    Score : every CHECK_EVERY_MIN (15) minutes FIRST_CHECK..LAST_CHECK (09:45-13:00), nearest weekly (spot = its parity forward,
            tape = NIFTY_F1): move since yesterday's close in 14-day ATRs (≥ 0.6 → ±3, ≥ 0.3 → ±2, ≥ 0.15 → ±1); put/call OI ≥
            PCR_HI (1.25) → +2, ≤ PCR_LO (0.7) → −2; spot vs max pain ±0.1 % → ±1; put wall: spot > 0.2 % below it → −1, within 0.6 %
            above → +1; call wall: > 0.2 % above → +1, within 0.6 % below → −1; option flow around ATM since REF_TIME (09:20, as #69):
            put writing beats call writing by FLOW_RATIO → +2 (mirror −2), long flow agreeing ±1, clamped ±3; futures basis over spot
            > +0.08 % → +1, < −0.08 % → −1; RSI(14) of 5-min futures ≥ 60 → +1, ≤ 40 → −1; MACD hist > 0 → +1 else −1; ATM IV up ≥ 3 %
            since 09:20 with the tape down > 0.1 % → −1, IV down ≥ 3 % with the tape up → +1. (The intraday futures OI build-up term
            needs all-months futures OI by the minute, which this repo does not have; it scores 0.)
    Entry : score ≥ BIAS_THRESHOLD (3) buys the first call strike above spot, ≤ −3 the first put below; LOTS (2), one trade a day.
            RANGE otherwise, from RANGE_TIME (11:00), if yesterday's VIX < VIX_AVOID (20): sell the first call ≥ max(spot × 1.008,
            call wall) and buy it RANGE_HEDGE_STRIKES (2) strikes higher; sell the first put ≤ min(spot × 0.992, put wall) and buy 2
            lower (RANGE_MODE both); a spread with credit > 50 % or < 2 % of its width is skipped.
    Exits : buys — stop max(price − |Δ| × 0.6 × ATR, 0.5 × price), target price + |Δ| × 1.2 × ATR books half, the rest's stop to
            cost; spreads — TARGET_CREDIT_PCT (50) % of the credit; EXIT_TIME 15:15.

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
from greeks import b76_delta, b76_iv, years_to   # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'option_chain_multifactor_bias_score'
    ref_time: str = os.environ.get('REF_TIME', '09:20')
    first_check: str = os.environ.get('FIRST_CHECK', '09:45')
    last_check: str = os.environ.get('LAST_CHECK', '13:00')
    check_every_min: int = int(os.environ.get('CHECK_EVERY_MIN', 15))
    range_time: str = os.environ.get('RANGE_TIME', '11:00')
    bias_threshold: int = int(os.environ.get('BIAS_THRESHOLD', 3))
    pcr_hi: float = float(os.environ.get('PCR_HI', 1.25))
    pcr_lo: float = float(os.environ.get('PCR_LO', 0.7))
    vix_avoid: float = float(os.environ.get('VIX_AVOID', 20.0))
    flow_strikes: int = int(os.environ.get('FLOW_STRIKES', 4))
    flow_ratio: float = float(os.environ.get('FLOW_RATIO', 1.25))
    range_mode: str = os.environ.get('RANGE_MODE', 'both')
    range_hedge_strikes: int = int(os.environ.get('RANGE_HEDGE_STRIKES', 2))
    target_credit_pct: float = float(os.environ.get('TARGET_CREDIT_PCT', 50))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lots: int = int(os.environ.get('LOTS', 2))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def row_at(tab, ts):
    r = tab[tab.index < ts]
    return r.iloc[-1] if len(r) else None


def score(day, oi, ts, ctx, cfg):
    """Returns (score, spot, call wall, put wall) or None."""
    F = day.fwd(ts)
    k0 = day.atm(ts)
    o = row_at(oi, ts)
    if F is None or o is None:
        return None
    sc = 0
    mv = (F - ctx['prev']) / ctx['atr']
    sc += int(np.sign(mv)) * (3 if abs(mv) >= 0.6 else 2 if abs(mv) >= 0.3 else 1 if abs(mv) >= 0.15 else 0)
    ce = {int(s[len(day.p):-2]): v for s, v in o.items() if s.endswith('CE') and v == v}
    pe = {int(s[len(day.p):-2]): v for s, v in o.items() if s.endswith('PE') and v == v}
    if not ce or not pe:
        return None
    pcr = sum(pe.values()) / max(sum(ce.values()), 1)
    sc += 2 if pcr >= cfg.pcr_hi else -2 if pcr <= cfg.pcr_lo else 0
    ks = np.array(sorted(set(ce) | set(pe)), float)
    cv, pv = np.array([ce.get(int(k), 0) for k in ks]), np.array([pe.get(int(k), 0) for k in ks])
    mp = ks[int(np.argmin([(cv * np.maximum(s - ks, 0) + pv * np.maximum(ks - s, 0)).sum() for s in ks]))]
    sc += 1 if F > mp * 1.001 else -1 if F < mp * 0.999 else 0
    cw, pw = max(ce, key=ce.get), max(pe, key=pe.get)
    sc += -1 if F < pw * 0.998 else 1 if F <= pw * 1.006 else 0
    sc += 1 if F > cw * 1.002 else -1 if F >= cw * 0.994 else 0
    r0 = row_at(oi, pd.Timestamp(f'{day.d} {cfg.ref_time}'))
    p0, p1 = row_at(day.close, pd.Timestamp(f'{day.d} {cfg.ref_time}')), row_at(day.close, ts)
    if r0 is not None and p0 is not None and p1 is not None:
        f = {(t, b): 0.0 for t in ('CE', 'PE') for b in 'wbcu'}
        for x in [s for s in day.strikes if abs(s - k0) <= cfg.flow_strikes * 50]:
            for t in ('CE', 'PE'):
                s = day.sym(x, t)
                doi, dp = o.get(s, np.nan) - r0.get(s, np.nan), p1.get(s, np.nan) - p0.get(s, np.nan)
                if np.isfinite(doi) and np.isfinite(dp):
                    f[(t, ('b' if dp > 0 else 'w') if doi > 0 else ('c' if dp > 0 else 'u'))] += abs(doi)
        fl = 2 if f[('PE', 'w')] > cfg.flow_ratio * f[('CE', 'w')] else -2 if f[('CE', 'w')] > cfg.flow_ratio * f[('PE', 'w')] else 0
        bull, bear = f[('CE', 'b')] + f[('PE', 'u')] + f[('CE', 'c')], f[('PE', 'b')] + f[('CE', 'u')] + f[('PE', 'c')]
        fl += 1 if bull > cfg.flow_ratio * bear else -1 if bear > cfg.flow_ratio * bull else 0
        sc += int(np.clip(fl, -3, 3))
    tape = ctx['f1'][ctx['f1'].index < ts]
    if len(tape):
        fp = float(tape.Close.iloc[-1])
        bs = (fp / F - 1) * 100
        sc += 1 if bs > 0.08 else -1 if bs < -0.08 else 0
        b5 = ctx['b5'][ctx['b5'].close_ts <= ts]
        if len(b5):
            sc += 1 if b5['rsi'].iloc[-1] >= 60 else -1 if b5['rsi'].iloc[-1] <= 40 else 0
            sc += 1 if b5['hist'].iloc[-1] > 0 else -1
        iv1 = ctx['iv'](day, ts)
        if np.isfinite(iv1) and np.isfinite(ctx['iv0']) and ctx['iv0'] > 0:
            tp = (fp / ctx['tape0'] - 1) * 100
            ch = (iv1 / ctx['iv0'] - 1) * 100
            sc += -1 if (ch >= 3 and tp < -0.1) else 1 if (ch <= -3 and tp > 0.1) else 0
    return sc, F, cw, pw


def run_period(cfg, start, end):
    f1 = fc.load('NIFTY_F1')
    f1 = f1[(f1.index.date >= start - datetime.timedelta(days=40)) & (f1.index.date <= end)]
    spot = fc.load('NIFTY')
    sd = ta.daily(spot)
    sd.index = sd.index.date
    atr = ta.atr(sd, 14)
    vix = fc.load('INDIAVIX')
    vc = vix.groupby(vix.index.date).Close.last()
    b5 = fc.session_bars(f1, 5)
    b5['rsi'] = ta.rsi(b5.Close, 14)
    _, _, b5['hist'] = ta.macd(b5.Close)

    def atm_iv(day, ts):
        F, k = day.fwd(ts), day.atm(ts)
        if F is None:
            return np.nan
        v = [b76_iv(F, k, years_to(ts, day.expiry), p, t) for t in ('CE', 'PE') for p in [day.at(day.sym(k, t), ts - pd.Timedelta(minutes=1), 'Close')] if p]
        v = [x for x in v if np.isfinite(x)]
        return float(np.mean(v)) if v else np.nan

    trades = []
    for d in io.sessions(start, end):
        day = io.Day(d)
        prev = sd[sd.index < d]
        if not day.ok or 'OI' not in day.ch or len(prev) < 15:
            continue
        oi = day.ch.pivot_table(index=day.ch.index, columns='symbol', values='OI').ffill()
        t_ref = pd.Timestamp(f'{d} {cfg.ref_time}')
        g = f1[f1.index.date == d]
        t0 = g[g.index < t_ref]
        ctx = dict(prev=float(prev.Close.iloc[-1]), atr=float(atr[prev.index[-1]]), f1=g, b5=b5[b5.index.date == d],
                   iv=atm_iv, iv0=atm_iv(day, t_ref), tape0=float(t0.Close.iloc[-1]) if len(t0) else np.nan)
        pv = vc[vc.index < d]
        vix_ok = len(pv) and pv.iloc[-1] < cfg.vix_avoid
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        qty1 = fc.lot(d, cfg.lot_mode)
        done = False
        for ts in pd.date_range(f'{d} {cfg.first_check}', f'{d} {cfg.last_check}', freq=f'{cfg.check_every_min}min'):
            r = score(day, oi, ts, ctx, cfg)
            if r is None:
                continue
            sc, S, cw, pw = r
            if abs(sc) >= cfg.bias_threshold:
                typ = 'CE' if sc > 0 else 'PE'
                kk = min([k for k in day.strikes if k > S], default=None) if typ == 'CE' else max([k for k in day.strikes if k < S], default=None)
                if kk is None:
                    continue
                s = day.sym(kk, typ)
                e = day.at(s, ts)
                if e is None:
                    continue
                dl = abs(b76_delta(S, kk, years_to(ts, day.expiry), e, typ))
                dl = dl if np.isfinite(dl) else 0.45
                stop, tgt = max(e - dl * 0.6 * ctx['atr'], 0.5 * e), e + dl * 1.2 * ctx['atr']
                b = day.bars(s)
                st = io.long_leg_exit(b, e, ts, t_end, stop)
                w = b[(b.index > ts) & (b.index < t_end)]
                h = w[w.High >= tgt]
                tg = (max(tgt, float(h.Open.iloc[0])), h.index[0]) if len(h) else None
                half = cfg.lots // 2
                if st and (tg is None or st[1] <= tg[1]):
                    legs = [(cfg.lots, st[0], st[1], 'leg stop')]
                elif tg:
                    st2 = io.long_leg_exit(b, e, tg[1] + pd.Timedelta(minutes=1), t_end, e)
                    legs = [(half, tg[0], tg[1], 'leg target'),
                            (cfg.lots - half,) + ((st2[0], st2[1], 'leg stop at cost') if st2 else (io.price_at_or_before(b, t_end), t_end, 'time'))]
                else:
                    legs = [(cfg.lots, io.price_at_or_before(b, t_end), t_end, 'time')]
                for n, xp, xt, why in legs:
                    if n <= 0:
                        continue
                    qty = qty1 * n
                    gross = (xp - e) * qty
                    brk, tax, slip = trade_costs(CHARGES, d, sell=xp * qty, buy=e * qty, orders=2, qty=qty)
                    trades.append(dict(date=d, entry_time=ts, exit_time=xt, side='long', exit_reason=why, symbol=s, score=sc, qty=qty, orders=2,
                                       entry_px=round(e, 2), exit_px=round(xp, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                                       taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(e * qty)))
                done = True
            elif ts >= pd.Timestamp(f'{d} {cfg.range_time}') and vix_ok and cfg.range_mode in ('both', 'calls', 'puts'):
                legs, wd = {}, cfg.range_hedge_strikes * 50
                if cfg.range_mode in ('both', 'calls'):
                    sc_ = min([k for k in day.strikes if k >= max(S * 1.008, cw)], default=None)
                    if sc_:
                        legs.update({'SC': (day.sym(sc_, 'CE'), -1), 'LC': (day.sym(sc_ + wd, 'CE'), 1)})
                if cfg.range_mode in ('both', 'puts'):
                    sp_ = max([k for k in day.strikes if k <= min(S * 0.992, pw)], default=None)
                    if sp_:
                        legs.update({'SP': (day.sym(sp_, 'PE'), -1), 'LP': (day.sym(sp_ - wd, 'PE'), 1)})
                entry = {n: day.at(s, ts) for n, (s, _) in legs.items()}
                if not legs or None in entry.values():
                    continue
                credit = sum(-sg * entry[n] for n, (_, sg) in legs.items())
                width = wd * (2 if len(legs) == 4 else 1)
                if not 0.02 * width <= credit <= 0.5 * width:
                    continue
                rr = po.walk(legs, entry, ts, t_end, target_value=credit * (1 - cfg.target_credit_pct / 100))
                if rr is None:
                    continue
                qty = qty1 * cfg.lots
                gross = sum(-sg * (entry[n] - rr['exit_px'][n]) for n, (_, sg) in legs.items()) * qty
                sell = sum(entry[n] if sg < 0 else rr['exit_px'][n] for n, (_, sg) in legs.items()) * qty
                buy = sum(rr['exit_px'][n] if sg < 0 else entry[n] for n, (_, sg) in legs.items()) * qty
                brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=2 * len(legs), qty=qty)
                trades.append(dict(date=d, entry_time=ts, exit_time=rr['exit_ts'], side='short', exit_reason=rr['reason'], symbol='range spreads',
                                   score=sc, qty=qty, orders=2 * len(legs), entry_px=round(credit, 2), exit_px=0.0, gross_pnl=round(gross, 2),
                                   slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=65_000 * cfg.lots))
                done = True
            if done:
                break
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
