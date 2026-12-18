"""Weekly double calendar in a calm VIX band, margin-% target / stop — NIFTY.

Rules (defaults in strategy.json):
    Entry : on the first session after a weekly expiry at ENTRY_TIME (09:31), if yesterday's India VIX is VIX_MIN..VIX_MAX
            (10-13.5): sell the CURRENT weekly (T0) call and put with |delta| nearest SHORT_DELTA (0.15) (Black-76 on the parity
            forward), and buy the NEXT weekly (T1) call / put priced closest to each short. 1 each. (The source's bid-ask screen
            needs quotes this archive does not keep; legs without a print at entry skip the week.)
    Exits : total P&L ≥ TARGET_MARGIN_PCT (1.5) % of MARGIN_PER_LOT (₹60,000) → target; loss ≥ STOP_MARGIN_PCT (2) % → stop
            (pos_options.walk, 1-min bars); else EXIT_TIME (15:15) on T0's expiry day (T1 sold back then).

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
from greeks import b76_delta, years_to        # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'weekly_double_calendar_vix_band_margin_pct_exits'
    entry_time: str = os.environ.get('ENTRY_TIME', '09:31')
    vix_min: float = float(os.environ.get('VIX_MIN', 10.0))
    vix_max: float = float(os.environ.get('VIX_MAX', 13.5))
    short_delta: float = float(os.environ.get('SHORT_DELTA', 0.15))
    margin_per_lot: float = float(os.environ.get('MARGIN_PER_LOT', 60000))
    target_margin_pct: float = float(os.environ.get('TARGET_MARGIN_PCT', 1.5))
    stop_margin_pct: float = float(os.environ.get('STOP_MARGIN_PCT', 2.0))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    vix = fc.load('INDIAVIX')
    vc = vix.groupby(vix.index.date).Close.last()
    days = io.sessions(start - datetime.timedelta(days=10), end + datetime.timedelta(days=10))
    trades = []
    for k in range(1, len(days)):
        d, p = days[k], days[k - 1]
        if d < start or d > end:
            continue
        labs_p = io.lx().get(p, [])
        if not labs_p or io.last_session(labs_p[0]) != p:
            continue
        pv = vc[vc.index < d]
        if not len(pv) or not cfg.vix_min <= pv.iloc[-1] <= cfg.vix_max:
            continue
        labs = io.lx().get(d, [])
        if len(labs) < 2:
            continue
        t0l, t1l = labs[0], labs[1]
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        d0, d1 = io.Day(d, label=t0l), io.Day(d, label=t1l)
        if not (d0.ok and d1.ok):
            continue
        F = d0.fwd(ts)
        tb = ts - pd.Timedelta(minutes=1)
        if F is None or tb not in d0.close.index or tb not in d1.close.index:
            continue
        T = years_to(ts, d0.expiry)
        legs, entry = {}, {}
        for typ in ('CE', 'PE'):
            row = d0.close.loc[tb]
            c = [(int(s[len(d0.p):-2]), v) for s, v in row.items() if s.endswith(typ) and v == v and v > 0]
            c = [(kk, abs(b76_delta(F, kk, T, v, typ)), v) for kk, v in c if (kk > F if typ == 'CE' else kk < F)]
            c = [x for x in c if np.isfinite(x[1])]
            if not c:
                break
            ks, _, _ = min(c, key=lambda x: abs(x[1] - cfg.short_delta))
            es = d0.at(d0.sym(ks, typ), ts)
            r1 = d1.close.loc[tb]
            c1 = [(int(s[len(d1.p):-2]), v) for s, v in r1.items() if s.endswith(typ) and v == v and v > 0]
            if es is None or not c1:
                break
            kl = min(c1, key=lambda x: abs(x[1] - es))[0]
            el = d1.at(d1.sym(kl, typ), ts)
            if el is None:
                break
            legs['S' + typ] = (d0.sym(ks, typ), -1)
            legs['L' + typ] = (d1.sym(kl, typ), 1)
            entry['S' + typ], entry['L' + typ] = es, el
        if len(legs) < 4:
            continue
        qty = fc.lot(d, cfg.lot_mode)
        net = sum(-sg * entry[n] for n, (_, sg) in legs.items())           # cost to close now (negative: a net debit)
        tgt_pts = cfg.target_margin_pct / 100 * cfg.margin_per_lot / qty
        stp_pts = cfg.stop_margin_pct / 100 * cfg.margin_per_lot / qty
        xd = io.last_session(t0l)
        r = po.walk(legs, entry, ts, pd.Timestamp(f'{xd} {cfg.exit_time}'), stop_value=net + stp_pts, target_value=net - tgt_pts,
                    stop_reason='stop % margin', target_reason='target % margin', time_reason='T0 expiry')
        if r is None:
            continue
        gross = sum(-sg * (entry[n] - r['exit_px'][n]) for n, (_, sg) in legs.items()) * qty
        sell = sum(entry[n] if sg < 0 else r['exit_px'][n] for n, (_, sg) in legs.items()) * qty
        buy = sum(r['exit_px'][n] if sg < 0 else entry[n] for n, (_, sg) in legs.items()) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=8, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='calendar', exit_reason=r['reason'], expiry=xd, qty=qty, orders=8,
                           entry_px=round(net, 2), exit_px=round(sum(-sg * r['exit_px'][n] for n, (_, sg) in legs.items()), 2),
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2),
                           margin=cfg.margin_per_lot))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
