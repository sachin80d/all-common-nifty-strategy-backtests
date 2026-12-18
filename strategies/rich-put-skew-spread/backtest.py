"""Put-skew extreme: sell the rich put side (25Δ / 10Δ put spread) when skew is at its 90th percentile — NIFTY monthly options, positional.

Rules (defaults in strategy.json; STRUCTURE put_spread):
    Skew  : daily at SCAN_TIME (15:15), nearest expiry with ≥ IV_MIN_DTE (7) calendar days: Black-76 IV of the ~SKEW_DELTA (0.25) put
            minus that of the ~0.25 call (OTM strikes, closes of the bar ending at 15:15, parity forward), in vol points. Percentile =
            % of the previous LOOKBACK_DAYS (252) readings below today's; needs MIN_SKEW_DAYS (40) readings. Cached in
            data_cache/put_skew_25d.csv (built from 2020-06 on).
    Entry : flat and percentile ≥ SKEW_PCT_HI (90) at 15:15: on the nearest monthly with ≥ MIN_DTE (10) days, sell the ~SHORT_DELTA
            (0.25) put, buy the ~WING_DELTA (0.10) put, 1 lot each (strikes by far_month.strike_for_delta; the monthly comes from the
            options lake, or the Dhan far-month lake / Black-76 estimate while it is the next monthly — see est_pct).
    Exits : spread value ≥ STOP_X (2) × credit (stop) or ≤ (1 − TP_PCT 50 %) × credit (target), every minute (pos_options.walk, fills at
            the level or the worse open); the skew percentile ≤ SKEW_PCT_EXIT (50) at a 15:15 scan ('skew normalised'); else EXIT_TIME
            (15:15) EXIT_DTE (5) trading sessions before the expiry.
STRUCTURE risk_reversal is not implemented.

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
import far_month as fm                        # noqa: E402
import fut_common as fc                       # noqa: E402
import intra_options as io                    # noqa: E402
import pos_options as po                      # noqa: E402
from greeks import b76_iv, b76_delta, years_to   # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)
SKEW_CACHE = os.path.join(os.path.dirname(HERE), 'data_cache', 'put_skew_25d.csv')


@dataclass
class Config:
    name: str = 'put_skew_extreme_sell_rich_side'
    scan_time: str = os.environ.get('SCAN_TIME', '15:15')
    skew_delta: float = float(os.environ.get('SKEW_DELTA', 0.25))
    skew_pct_hi: float = float(os.environ.get('SKEW_PCT_HI', 90))
    skew_pct_exit: float = float(os.environ.get('SKEW_PCT_EXIT', 50))
    lookback_days: int = int(os.environ.get('LOOKBACK_DAYS', 252))
    min_skew_days: int = int(os.environ.get('MIN_SKEW_DAYS', 40))
    iv_min_dte: int = int(os.environ.get('IV_MIN_DTE', 7))
    structure: str = os.environ.get('STRUCTURE', 'put_spread')
    short_delta: float = float(os.environ.get('SHORT_DELTA', 0.25))
    wing_delta: float = float(os.environ.get('WING_DELTA', 0.10))
    min_dte: int = int(os.environ.get('MIN_DTE', 10))
    stop_x: float = float(os.environ.get('STOP_X', 2.0))
    tp_pct: float = float(os.environ.get('TP_PCT', 50))
    exit_dte: int = int(os.environ.get('EXIT_DTE', 5))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def skew_on(d, cfg):
    day = io.Day(d, min_dte=cfg.iv_min_dte)
    if not day.ok:
        return np.nan
    ts = pd.Timestamp(f'{d} {cfg.scan_time}')
    F = day.fwd(ts)
    t = ts - pd.Timedelta(minutes=1)
    if F is None or t not in day.close.index:
        return np.nan
    row = day.close.loc[t]
    T = years_to(ts, day.expiry)
    best = {}
    for typ in ('PE', 'CE'):
        cand = []
        for k in day.strikes:
            if (typ == 'PE' and k >= F) or (typ == 'CE' and k <= F):
                continue
            px = row.get(day.sym(k, typ), np.nan)
            if not np.isfinite(px):
                continue
            dl = b76_delta(F, k, T, px, typ)
            if np.isfinite(dl):
                cand.append((abs(abs(dl) - cfg.skew_delta), k, px))
        if not cand:
            return np.nan
        _, k, px = min(cand)
        best[typ] = b76_iv(F, k, T, px, typ)
    return 100 * (best['PE'] - best['CE'])


def skew_series(cfg, until):
    s = pd.read_csv(SKEW_CACHE, parse_dates=['date']).set_index('date')['skew'] if os.path.exists(SKEW_CACHE) else pd.Series(dtype=float)
    s.index = pd.to_datetime(s.index).date
    have = set(s.index)
    new = {}
    for d in io.sessions(datetime.date(2020, 6, 1), until):
        if d not in have:
            new[d] = skew_on(d, cfg)
    if new:
        s = pd.concat([s, pd.Series(new)]).sort_index()
        pd.DataFrame({'date': s.index, 'skew': s.values}).to_csv(SKEW_CACHE, index=False)
    return s.dropna()


def run_period(cfg, start, end):
    assert cfg.structure == 'put_spread', 'only STRUCTURE=put_spread is implemented'
    sk = skew_series(cfg, end + datetime.timedelta(days=60))
    vals, dates = sk.values, list(sk.index)
    pct = {}
    for i, d in enumerate(dates):
        w = vals[max(0, i - cfg.lookback_days):i]
        if len(w) >= cfg.min_skew_days:
            pct[d] = 100 * float((w < vals[i]).mean())
    days = fm.trading_days(start - datetime.timedelta(days=10), end + datetime.timedelta(days=60))
    fm.setup(days)
    mexp = fm.monthly_expiries(days)
    trades, free = [], start
    for d in [x for x in days if start <= x <= end]:
        if d < free or pct.get(d, -1) < cfg.skew_pct_hi:
            continue
        E = next((e for e in mexp if (e - d).days >= cfg.min_dte), None)
        if E is None:
            continue
        sess = [x for x in days if x <= E]
        if len(sess) <= cfg.exit_dte:
            continue
        xd = sess[-1 - cfg.exit_dte]
        ts = pd.Timestamp(f'{d} {cfg.scan_time}')
        if xd <= d:
            continue
        ks, kl = fm.strike_for_delta(d, E, ts, cfg.short_delta, 'PE')[0], fm.strike_for_delta(d, E, ts, cfg.wing_delta, 'PE')[0]
        if ks is None or kl is None or kl >= ks:
            continue
        es, _ = fm.quote(d, E, ks, 'PE', ts)
        el, _ = fm.quote(d, E, kl, 'PE', ts)
        if es is None or el is None or es <= el:
            continue
        credit = es - el
        t_end = pd.Timestamp(f'{xd} {cfg.exit_time}')
        norm_day = next((x for x in dates if d < x <= xd and pct.get(x, 100) <= cfg.skew_pct_exit), None)
        reason_end = f'{cfg.exit_dte} sessions before expiry'
        if norm_day is not None and pd.Timestamp(f'{norm_day} {cfg.scan_time}') < t_end:
            t_end, reason_end = pd.Timestamp(f'{norm_day} {cfg.scan_time}'), 'skew normalised'
        p = po.prefix(E)
        legs = {'S': (f'{p}{ks}PE', -1), 'L': (f'{p}{kl}PE', 1)}
        fm.CTX.update({s: E for s, _ in legs.values()})
        r = po.walk(legs, {'S': es, 'L': el}, ts, t_end, stop_value=cfg.stop_x * credit, target_value=(1 - cfg.tp_pct / 100) * credit,
                    stop_reason=f'stop {cfg.stop_x:g}x credit', target_reason=f'target {cfg.tp_pct:g}%', time_reason=reason_end)
        if r is None:
            print(f'  skipped {d}: exit could not be priced'); continue
        held = [fm.EST[(x, s)][(fm.EST[(x, s)].index >= ts) & (fm.EST[(x, s)].index <= r['exit_ts'])]
                for x in po.sessions(d, r['exit_ts'].date()) for s, _ in legs.values() if (x, s) in fm.EST]
        est = float(pd.concat(held).mean()) if held else np.nan
        qty = fc.lot(d, cfg.lot_mode)
        xs, xl = r['exit_px']['S'], r['exit_px']['L']
        gross = ((es - xs) + (xl - el)) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=(es + xl) * qty, buy=(xs + el) * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='short', exit_reason=r['reason'], expiry=E,
                           short_strike=ks, long_strike=kl, skew_pct=round(pct[d], 1), qty=qty, orders=4,
                           entry_px=round(credit, 2), exit_px=round(xs - xl, 2), est_pct=round(100 * est, 1),
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=65_000))
        print(f"    {d} → {r['exit_ts']:%Y-%m-%d %H:%M} {E} {ks}/{kl}PE credit {credit:.1f} {r['reason']} gross ₹{gross:,.0f} est {100 * est:.0f}%", flush=True)
        free = r['exit_ts'].date() + datetime.timedelta(days=1)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period, note='next-monthly legs partly model-priced, see est_pct')
