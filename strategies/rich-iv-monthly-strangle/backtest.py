"""IVP / IVR-gated short strangle — NIFTY monthly 0.16-delta strangle, positional.

Rules (defaults in strategy.json):
    IV     : one ATM IV reading per session at SCAN_TIME (15:15): the mean of the ATM call and
             put IV of the nearest expiry with at least IV_MIN_DTE (7) calendar days left.
    IVP    : % of the previous readings (up to LOOKBACK_DAYS 252) below today's; IVR = (IV -
             min) / (max - min) over the same window. Expanding window from the start of the
             run; needs MIN_IV_DAYS (40) readings. GATE ivp / ivr / both.
    Entry  : when flat, at 15:15 on a day with IVP >= IVP_THRESHOLD (80) (IVR >= 50 for ivr):
             sell the ~SHORT_DELTA (0.16) call and put of the nearest monthly expiry with at
             least MIN_DTE (5) calendar days left. USE_WINGS adds bought ~WING_DELTA (0.05) wings.
    Exits  : target TARGET_PCT (50) % of the credit captured; stop when the loss reaches
             STOP_MULT (2) × the credit; otherwise 15:15 on the session EXIT_DAYS_BEFORE (1)
             before expiry. A new entry can follow on the next qualifying 15:15 (same day too).

Execution: prices are the 15:15 bar's open (known at 15:15); IV and delta are Black-76 on the
expiry's parity forward (the archive's IV / delta columns are missing in some eras). The
position is walked minute by minute by pos_options.walk (stop / target / gap rules there).
Data limit: the options archive holds the nearest two weeklies plus, most days, the current
monthly; days when the monthly to sell isn't stored are counted as skipped.

    python backtest.py 2021-10-01 2026-09-30
"""
import argparse
import datetime
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import pos_options as po                      # noqa: E402
from greeks import b76_delta, b76_iv, years_to  # noqa: E402
from costs import strategy_charges, trade_costs  # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'ivp_ivr_gated_short_strangle'
    scan_time: str = os.environ.get('SCAN_TIME', '15:15')
    gate: str = os.environ.get('GATE', 'ivp')
    ivp_threshold: float = float(os.environ.get('IVP_THRESHOLD', 80))
    ivr_threshold: float = float(os.environ.get('IVR_THRESHOLD', 50))
    lookback_days: int = int(os.environ.get('LOOKBACK_DAYS', 252))
    min_iv_days: int = int(os.environ.get('MIN_IV_DAYS', 40))
    iv_min_dte: int = int(os.environ.get('IV_MIN_DTE', 7))
    iv_source: str = os.environ.get('IV_SOURCE', 'archive')            # 'archive' IV column (Black-76 where missing) | 'b76'
    short_delta: float = float(os.environ.get('SHORT_DELTA', 0.16))
    use_wings: bool = os.environ.get('USE_WINGS', '0') == '1'
    wing_delta: float = float(os.environ.get('WING_DELTA', 0.05))
    min_dte: int = int(os.environ.get('MIN_DTE', 5))
    target_pct: float = float(os.environ.get('TARGET_PCT', 50))
    stop_mult: float = float(os.environ.get('STOP_MULT', 2.0))
    exit_days_before: int = int(os.environ.get('EXIT_DAYS_BEFORE', 1))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    workers: int = int(os.environ.get('WORKERS', 6))
    run_tag: str = os.environ.get('RUN_TAG', '')


def _iv_reading(args):
    d, scan_time, min_dte, iv_source = args
    labs = [l for l in po.lx()[d] if (l - d).days >= min_dte]
    if not labs:
        return d, np.nan
    lab = min(labs)
    ts = pd.Timestamp(f'{d} {scan_time}')
    try:
        ch, F, _ = po.chain_at(ts, lab)
    except Exception:
        return d, np.nan
    if F is None:
        return d, np.nan
    T = years_to(ts, po.expiry_day(lab))
    k = min((k for k in ch if len(ch[k]) == 2), key=lambda k: abs(k - F), default=None)
    if k is None:
        return d, np.nan
    if iv_source == 'archive':                       # the archive's own IV column, where the era has it
        a = po.iv_at(ts, lab, k)
        if a is not None:
            return d, a
    ivs = [b76_iv(F, k, T, ch[k][t], t) for t in ('CE', 'PE')]
    return d, float(np.nanmean(ivs)) * 100 if np.isfinite(ivs).any() else np.nan


def iv_series(days, cfg):
    cache = os.path.join(HERE, f'data_cache_atm_iv_{cfg.iv_source}.csv')
    have = {}
    if os.path.exists(cache):
        c = pd.read_csv(cache, parse_dates=['date'])
        have = dict(zip(c.date.dt.date, c.iv))
    todo = [d for d in days if d not in have]
    if todo:
        with ProcessPoolExecutor(max_workers=cfg.workers) as ex:
            for d, v in ex.map(_iv_reading, [(d, cfg.scan_time, cfg.iv_min_dte, cfg.iv_source) for d in todo], chunksize=8):
                have[d] = v
        pd.Series(have, name='iv').rename_axis('date').sort_index().reset_index().to_csv(cache, index=False)
    return pd.Series({d: have[d] for d in days})


def pick(ch, F, T, typ, target):
    c = [(k, abs(b76_delta(F, k, T, v[typ], typ))) for k, v in ch.items() if typ in v and (k > F if typ == 'CE' else k < F)]
    c = [x for x in c if np.isfinite(x[1])]
    if not c or not any(x[1] <= target for x in c):
        return None
    return min(c, key=lambda x: abs(x[1] - target))[0]


def run_period(cfg, start, end):
    days = po.sessions(start, end)
    iv = iv_series(days, cfg)
    monthly = sorted(lab for lab, _ in fc.monthly_expiries())
    trades, skips, free_from = [], [], None
    hist = []
    for i, d in enumerate(days):
        v = iv[d]
        prev = hist[-cfg.lookback_days:]
        if np.isfinite(v):
            hist.append(v)
        if not np.isfinite(v) or len(prev) < cfg.min_iv_days:
            continue
        ivp = 100 * np.mean(np.array(prev) < v)
        ivr = 100 * (v - min(prev)) / (max(prev) - min(prev)) if max(prev) > min(prev) else 0
        ok = {'ivp': ivp >= cfg.ivp_threshold, 'ivr': ivr >= cfg.ivr_threshold,
              'both': ivp >= cfg.ivp_threshold and ivr >= cfg.ivr_threshold}[cfg.gate]
        ts = pd.Timestamp(f'{d} {cfg.scan_time}')
        if not ok or (free_from is not None and ts < free_from):
            continue
        lab = next((m for m in monthly if (m - d).days >= cfg.min_dte), None)
        if lab is None or lab not in po.lx()[d]:
            skips.append((d, 'monthly to sell not stored that day')); continue
        ch, F, _ = po.chain_at(ts, lab)
        if F is None:
            skips.append((d, 'no chain at scan time')); continue
        xday = po.expiry_day(lab)
        T = years_to(ts, xday)
        kc, kp = pick(ch, F, T, 'CE', cfg.short_delta), pick(ch, F, T, 'PE', cfg.short_delta)
        if kc is None or kp is None:
            skips.append((d, 'strike band too narrow for the target delta')); continue
        p = po.prefix(lab)
        legs = {'CE': (f'{p}{kc}CE', -1), 'PE': (f'{p}{kp}PE', -1)}
        entry = {'CE': ch[kc]['CE'], 'PE': ch[kp]['PE']}
        if cfg.use_wings:
            wc, wp = pick(ch, F, T, 'CE', cfg.wing_delta), pick(ch, F, T, 'PE', cfg.wing_delta)
            if wc is None or wp is None:
                skips.append((d, 'strike band too narrow for the wings')); continue
            legs.update(WCE=(f'{p}{wc}CE', 1), WPE=(f'{p}{wp}PE', 1)); entry.update(WCE=ch[wc]['CE'], WPE=ch[wp]['PE'])
        credit = sum(-legs[k][1] * entry[k] for k in legs)
        sess = po.sessions(d, xday)
        if len(sess) <= cfg.exit_days_before:
            continue
        t_end = pd.Timestamp(f'{sess[-1 - cfg.exit_days_before]} {cfg.exit_time}')
        if t_end <= ts:
            continue
        r = po.walk(legs, entry, ts, t_end, stop_value=credit * (1 + cfg.stop_mult), target_value=credit * (1 - cfg.target_pct / 100),
                    time_reason='pre-expiry exit')
        if r is None:
            skips.append((d, 'exit could not be priced')); continue
        lot = fc.lot(d, cfg.lot_mode); qty = lot
        gross = sum((entry[k] - r['exit_px'][k]) * -legs[k][1] for k in legs) * qty
        sell = sum((entry[k] if legs[k][1] < 0 else r['exit_px'][k]) for k in legs) * qty
        buy = sum((r['exit_px'][k] if legs[k][1] < 0 else entry[k]) for k in legs) * qty
        orders = 2 * len(legs)
        brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=orders, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='short', exit_reason=r['reason'],
                           expiry=xday, ce_strike=kc, pe_strike=kp, iv=round(v, 2), ivp=round(ivp, 1), qty=qty, orders=orders,
                           entry_px=round(credit, 2), exit_px=round(sum(-legs[k][1] * r['exit_px'][k] for k in legs), 2),
                           ce_entry=entry['CE'], pe_entry=entry['PE'], ce_exit=round(r['exit_px']['CE'], 2), pe_exit=round(r['exit_px']['PE'], 2),
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2),
                           margin=(120_000 if d.year >= 2025 else 75_000)))
        free_from = r['exit_ts']
    if skips:
        print('  skipped entries: ' + '; '.join(f'{k} ×{v}' for k, v in pd.Series([w for _, w in skips]).value_counts().items()))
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
