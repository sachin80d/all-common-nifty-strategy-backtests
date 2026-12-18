"""Iron condor, roll the untested side at 2x, then iron fly — NIFTY weekly, positional.

Rules (defaults in strategy.json):
    Entry  : when flat, at ENTRY_TIME (09:20) — or the minute after a cycle closes on its own
             expiry day — take the nearest weekly expiring after today, if it has not been traded
             yet and has at least MIN_ENTRY_DTE (3) calendar days left: sell the ~SHORT_DELTA
             (0.16) call and put, buy wings WING_PTS (200) further out.
    Adjust : once a minute, when a short trades at >= TRIGGER (2) × its reference premium (entry,
             or its premium at the last roll), buy back the OTHER short and its wing and re-sell
             that side at the strike whose premium is closest to the tested short's current
             premium, never past the tested short's strike, with a new wing 200 beyond. At most
             MAX_ADJUSTMENTS (3) rolls. When the rolled short reaches the tested strike the
             position is an iron fly: no more rolls.
    Exits  : at the fly stage, close everything when the index goes more than BREACH_STRIKES (1)
             strike step further in the tested direction than the fly strike (or than where it
             stood when the fly was formed, if already beyond); otherwise EXIT_TIME (15:15) on
             expiry day. No target, no stop.

Execution: minute checks use each 1-minute bar's close (the source checks once a minute and its
exits fall on whole minutes) and fills are at that close. Delta is Black-76 on the weekly's
parity forward. The index for the breach test is NIFTY spot plus the carry measured at entry
(forward - spot), as the source does with the future.

    python backtest.py 2021-10-01 2026-09-30
"""
import argparse
import datetime
import json
import os
import sys
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import pos_options as po                      # noqa: E402
from greeks import b76_delta, years_to        # noqa: E402
from costs import strategy_charges, trade_costs  # noqa: E402
from nsefo_lake import options as lake_options  # noqa: E402

CHARGES = strategy_charges(HERE)
STEP = 50


@dataclass
class Config:
    name: str = 'iron_condor_roll_untested_at_2x_then_iron_fly'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    min_entry_dte: int = int(os.environ.get('MIN_ENTRY_DTE', 3))
    short_delta: float = float(os.environ.get('SHORT_DELTA', 0.16))
    wing_pts: int = int(os.environ.get('WING_PTS', 200))
    trigger: float = float(os.environ.get('TRIGGER', 2.0))
    max_adjustments: int = int(os.environ.get('MAX_ADJUSTMENTS', 3))
    breach_strikes: int = int(os.environ.get('BREACH_STRIKES', 1))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def day_chain(d, label):
    """{strike: {'CE': bars, 'PE': bars}} for every stored strike of `label` on day d (1-min OHLC)."""
    p = po.prefix(label)
    _, ch = lake_options.load_day(d, user_filters=[('symbol', '>=', p), ('symbol', '<', p + 'Z')])
    out = {}
    if ch.empty:
        return out
    ch = ch[ch.symbol.str.startswith(p)]
    for s, g in ch.groupby('symbol'):
        g = g[['Open', 'High', 'Low', 'Close']].where(lambda x: x > 0).dropna()
        if len(g):
            out.setdefault(int(s[len(p):-2]), {})[s[-2:]] = g
    return out


def px_at(chain, k, typ, ts, field='Close'):
    b = chain.get(k, {}).get(typ)
    if b is None:
        return None
    b = b[b.index <= ts]
    return float(b[field].iloc[-1]) if len(b) and b.index[-1].date() == ts.date() else None


_SPOT = None


def _spot():
    global _SPOT
    if _SPOT is None:
        _SPOT = fc.load('NIFTY')
    return _SPOT


def run_cycle(args):
    t0, label, cfg = args
    d = t0.date()
    xday = po.expiry_day(label)
    t_end = pd.Timestamp(f'{xday} {cfg.exit_time}')
    ch0, F, spot0 = po.chain_at(t0, label)
    if F is None:
        return None, 'no chain at entry'
    T = years_to(t0, xday)

    def pick(typ):
        c = [(k, abs(b76_delta(F, k, T, v[typ], typ))) for k, v in ch0.items() if typ in v and (k > F if typ == 'CE' else k < F)]
        c = [x for x in c if np.isfinite(x[1])]
        if not c or not any(x[1] <= cfg.short_delta for x in c):
            return None
        return min(c, key=lambda x: abs(x[1] - cfg.short_delta))[0]
    kc, kp = pick('CE'), pick('PE')
    if kc is None or kp is None:
        return None, 'strike band too narrow for the target delta'
    pos = {'SC': (kc, 'CE', -1), 'SP': (kp, 'PE', -1), 'WC': (kc + cfg.wing_pts, 'CE', 1), 'WP': (kp - cfg.wing_pts, 'PE', 1)}
    if any(ch0.get(k, {}).get(t) is None for k, t, _ in pos.values()):
        return None, 'a leg has no price at entry'
    epx = {n: ch0[k][t] for n, (k, t, _) in pos.items()}
    ref = {'SC': epx['SC'], 'SP': epx['SP']}
    carry = F - spot0
    realised, orders, rolls = 0.0, 8, 0
    sell = sum(epx[n] for n, (_, _, s) in pos.items() if s < 0)
    buy = sum(epx[n] for n, (_, _, s) in pos.items() if s > 0)
    fly, fly_level, tested_dir = False, None, 0
    spot = _spot()
    for day in po.sessions(d, xday):
        chain = day_chain(day, label)
        lo = t0 if day == d else pd.Timestamp(f'{day} 09:15')
        hi = t_end if day == xday else pd.Timestamp(f'{day} 15:30')
        sp = spot[(spot.index >= lo) & (spot.index < hi)].Close
        for ts, s_close in sp.items():
            if ts == t0:
                continue                                  # entry minute
            if fly:
                idx = s_close + carry
                if (tested_dir > 0 and idx > fly_level) or (tested_dir < 0 and idx < fly_level):
                    return close_all(pos, epx, chain, ts, realised, sell, buy, orders, rolls, 'iron fly breached', t0, label, cfg)
                continue
            if rolls >= cfg.max_adjustments:
                continue
            for tested, other in (('SC', 'SP'), ('SP', 'SC')):
                k_t, typ_t, _ = pos[tested]
                p_t = px_at(chain, k_t, typ_t, ts)
                if p_t is None or p_t < cfg.trigger * ref[tested]:
                    continue
                # roll the other side toward the tested short
                k_o, typ_o, _ = pos[other]
                wing = 'WP' if other == 'SP' else 'WC'
                k_w = pos[wing][0]
                p_o, p_w = px_at(chain, k_o, typ_o, ts), px_at(chain, k_w, typ_o, ts)
                if p_o is None or p_w is None:
                    continue
                realised += (epx[other] - p_o) + (p_w - epx[wing])
                buy += p_o; sell += p_w
                cands = [k for k in chain if typ_o in chain[k] and (k <= k_t if typ_o == 'PE' else k >= k_t)
                         and (k > k_o if typ_o == 'PE' else k < k_o)]
                cands = [(k, px_at(chain, k, typ_o, ts)) for k in cands]
                cands = [x for x in cands if x[1] is not None]
                if not cands:
                    continue
                k_new = min(cands, key=lambda x: abs(x[1] - p_t))[0]
                k_nw = k_new - cfg.wing_pts if typ_o == 'PE' else k_new + cfg.wing_pts
                p_new, p_nw = px_at(chain, k_new, typ_o, ts), px_at(chain, k_nw, typ_o, ts)
                if p_new is None or p_nw is None:
                    return None, f'roll strikes not stored ({k_new}/{k_nw}{typ_o})'
                pos[other], pos[wing] = (k_new, typ_o, -1), (k_nw, typ_o, 1)
                epx[other], epx[wing] = p_new, p_nw
                sell += p_new; buy += p_nw
                ref = {tested: p_t, other: p_new}
                rolls += 1; orders += 4
                if k_new == k_t:
                    fly, tested_dir = True, (1 if typ_t == 'CE' else -1)
                    idx = s_close + carry
                    base = max(k_t, idx) if tested_dir > 0 else min(k_t, idx)
                    fly_level = base + tested_dir * cfg.breach_strikes * STEP
                break
    chain = day_chain(xday, label)
    return close_all(pos, epx, chain, t_end, realised, sell, buy, orders, rolls, 'expiry', t0, label, cfg, at_open=True)


def close_all(pos, epx, chain, ts, realised, sell, buy, orders, rolls, reason, t0, label, cfg, at_open=False):
    d = t0.date()
    pts = realised
    for n, (k, t, s) in pos.items():
        b = chain.get(k, {}).get(t)
        if b is None:
            return None, f'{n} {k}{t} not stored at exit'
        at = b[b.index == ts]
        p = float(at.Open.iloc[0]) if at_open and len(at) else px_at(chain, k, t, ts)
        if p is None:
            return None, f'{n} {k}{t} has no price at exit'
        pts += (epx[n] - p) * -s
        if s < 0:
            buy += p
        else:
            sell += p
    lot = fc.lot(d, cfg.lot_mode)
    brk, tax, slip = trade_costs(CHARGES, d, sell=sell * lot, buy=buy * lot, orders=orders, qty=lot)
    gross = pts * lot
    return dict(date=d, entry_time=t0, exit_time=ts, side='short', exit_reason=reason,
                expiry=po.expiry_day(label), rolls=rolls, qty=lot, orders=orders, entry_px=0.0, exit_px=round(pts, 2),
                gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2),
                margin=65_000), None


def run_period(cfg, start, end):
    days = po.sessions(start, end)
    trades, skips, traded, busy_until = [], [], set(), None
    for d in days:
        t0 = pd.Timestamp(f'{d} {cfg.entry_time}')
        if busy_until is not None:
            if busy_until.date() > d or (busy_until.date() == d and busy_until.time() >= datetime.time(15, 15)):
                continue
            if busy_until.date() == d:
                t0 = max(t0, busy_until + pd.Timedelta(minutes=1))
        labs = [l for l in po.lx()[d] if po.expiry_day(l) > d]
        if not labs:
            continue
        lab = min(labs)
        if lab in traded or (lab - d).days < cfg.min_entry_dte:
            continue
        try:
            t, why = run_cycle((t0, lab, cfg))
        except Exception as e:
            t, why = None, f'error: {type(e).__name__}: {e}'
        if t:                                          # a data skip doesn't use up the weekly; try again next session
            trades.append(t); busy_until = t['exit_time']; traded.add(lab)
        else:
            skips.append((d, why))
    if skips:
        print('  skipped cycles: ' + '; '.join(f'{k} ×{v}' for k, v in pd.Series([w for _, w in skips]).value_counts().items()))
    return pd.DataFrame(trades)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('start', nargs='?', default='2021-10-01')
    ap.add_argument('end', nargs='?', default='2026-09-30')
    a = ap.parse_args()
    cfg = Config()
    print(f'{cfg.name}: {asdict(cfg)}')
    out_dir = os.path.join(HERE, 'trade_logs')
    start, end = datetime.date.fromisoformat(a.start), datetime.date.fromisoformat(a.end)
    fc.report(run_period(cfg, start, end), cfg.name, start, end, out_dir, run_tag=cfg.run_tag)


if __name__ == '__main__':
    main()
