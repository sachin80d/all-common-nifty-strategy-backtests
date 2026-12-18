"""PCR (OI) extreme, contrarian, positional — NIFTY near-month futures.

Rules (defaults in strategy.json):
    Signal : each day at SIGNAL_TIME (15:20), PCR = total put OI / total call OI of the
             nearest expiry that is not expiring today. PCR >= UPPER (1.3) → contrarian LONG;
             PCR <= LOWER (0.7) → contrarian SHORT.
    Entry  : the next trading day at ENTRY_TIME (09:20), 1 lot of the near-month future. One
             position at a time.
    Exits  : (a) stop ATR_MULT (1.0) × ATR(14) of the daily futures bars as of the close before
             entry; (b) PCR back inside 0.8..1.2 at 15:20 of any held day; (c) 15:20 of the
             MAX_HOLD_DAYS (5)-th day held (entry day = day 1); (d) 15:20 on the contract's
             monthly expiry day.
    Re-entry : only after PCR has been inside the neutral band at a daily check since the
             last trade.

Data: the PCR uses every strike, from NSE's end-of-day F&O bhavcopy (nse_fo_bhavcopy.py) —
the 1-minute archive keeps only a band of strikes, which moves the PCR a lot from Mar 2026
(PCR_SOURCE=band uses the archive's 15:20 OI instead). End-of-day OI is known only after the
close, so a PCR-neutral exit decided on it is taken at the session's last bar, not 15:20 (in
the early data, where the archive's band is wide, the 15:20 and end-of-day PCRs correlate
0.994). Futures prices are NIFTY_F1 1-minute bars; the stop fills at the level, or the bar's
open on a gap; positions roll on fut_common.f1_roll_days().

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
from costs import strategy_charges           # noqa: E402
from listed_expiries import listed_expiries, options_lake_for_date  # noqa: E402
from nsefo_lake import options as lake_options  # noqa: E402

CHARGES = strategy_charges(HERE)
NEUTRAL_LO, NEUTRAL_HI = 0.8, 1.2


@dataclass
class Config:
    name: str = 'pcr_oi_extreme_contrarian_positional'
    upper: float = float(os.environ.get('UPPER', 1.3))
    lower: float = float(os.environ.get('LOWER', 0.7))
    max_hold_days: int = int(os.environ.get('MAX_HOLD_DAYS', 5))
    atr_n: int = int(os.environ.get('ATR_N', 14))
    atr_mult: float = float(os.environ.get('ATR_MULT', 1.0))
    signal_time: str = os.environ.get('SIGNAL_TIME', '15:20')
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    workers: int = int(os.environ.get('WORKERS', 6))
    pcr_source: str = os.environ.get('PCR_SOURCE', 'eod')               # 'eod' (bhavcopy, all strikes) | 'band' (archive 15:20)
    run_tag: str = os.environ.get('RUN_TAG', '')


def _label_expiry_days(lx):
    days = sorted(lx)
    out = {}
    for lab in sorted({e for v in lx.values() for e in v}):
        ds = [d for d in days if lab in lx[d]]
        out[lab] = max(ds)
    return out


def _pcr(args):
    d, labels, exp_day, signal_time = args
    lab = next((l for l in labels if exp_day[l] > d), None)
    if lab is None:
        return d, np.nan
    pre = f"NIFTY{lab.day:02d}{lab.strftime('%b').upper()}{lab.strftime('%y')}"
    try:
        _, ch = lake_options.load_day(d, user_filters=[('symbol', '>=', pre), ('symbol', '<', pre + 'Z')])
    except Exception:
        return d, np.nan
    t = pd.Timestamp(f'{d} {signal_time}') - pd.Timedelta(minutes=1)
    at = ch[(ch.index == t) & ch.symbol.str.startswith(pre)]
    if at.empty or 'OI' not in at:
        return d, np.nan
    pe, ce = at[at.symbol.str.endswith('PE')].OI.sum(), at[at.symbol.str.endswith('CE')].OI.sum()
    return d, float(pe / ce) if ce > 0 else np.nan


def eod_pcr(days):
    from nse_fo_bhavcopy import load_day
    out = {}
    for d in days:
        b = load_day(d)
        if b is None:
            continue
        o = b[b.kind != 'FUT']
        labs = sorted(e for e in set(o.expiry) if e > d)
        if not labs:
            continue
        x = o[o.expiry == labs[0]]
        ce = x[x.kind == 'CE'].oi.sum()
        out[d] = float(x[x.kind == 'PE'].oi.sum() / ce) if ce > 0 else np.nan
    return pd.Series({d: out.get(d, np.nan) for d in days})


def daily_pcr(days, cfg):
    lx = listed_expiries()
    exp_day = _label_expiry_days(lx)
    cache = os.path.join(HERE, 'data_cache_pcr.csv')
    have = pd.read_csv(cache, parse_dates=['date']).assign(date=lambda x: x.date.dt.date).set_index('date').pcr.to_dict() if os.path.exists(cache) else {}
    todo = [d for d in days if d not in have and d in lx]
    if todo:
        with ProcessPoolExecutor(max_workers=cfg.workers) as ex:
            for d, p in ex.map(_pcr, [(d, lx[d], exp_day, cfg.signal_time) for d in todo], chunksize=8):
                have[d] = p
        pd.Series(have, name='pcr').rename_axis('date').sort_index().reset_index().to_csv(cache, index=False)
    return pd.Series({d: have.get(d, np.nan) for d in days})


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    g = m1.groupby(m1.index.date)
    dl = pd.DataFrame({'High': g.High.max(), 'Low': g.Low.min(), 'Close': g.Close.last()})
    pc = dl.Close.shift(1)
    tr = pd.concat([dl.High - dl.Low, (dl.High - pc).abs(), (dl.Low - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / cfg.atr_n, adjust=False).mean()
    days = [d for d in dl.index if start <= d <= end]
    pcr = eod_pcr(days) if cfg.pcr_source == 'eod' else daily_pcr(days, cfg)
    expiry_days = fc.f1_roll_days()                 # the day NIFTY_F1's contract ends
    trades, pos, armed = [], None, True
    t_sig = datetime.time.fromisoformat(cfg.signal_time)
    for i, d in enumerate(days):
        day = m1[m1.index.date == d]
        if pos:
            side, ets, epx, stop, held = pos
            held += 1
            t_chk = pd.Timestamp(f'{d} {cfg.signal_time}')
            w = day[(day.index > ets) & (day.index < t_chk)]
            hit = w[(w.Low <= stop) if side > 0 else (w.High >= stop)]
            if len(hit):
                r = hit.iloc[0]
                px = min(stop, r.Open) if side > 0 else max(stop, r.Open)
                trades.append(fc.trade_row(CHARGES, ets, hit.index[0], side, epx, px, 'stop', fc.lot(ets.date(), cfg.lot_mode)))
                pos = None
            else:
                p = pcr.get(d, np.nan)
                why = ('pcr neutral' if NEUTRAL_LO <= p <= NEUTRAL_HI else
                       'contract expiry' if d in expiry_days else
                       'max days' if held >= cfg.max_hold_days else None)
                if why:
                    if why == 'pcr neutral' and cfg.pcr_source == 'eod':
                        px, at = float(day.Close.iloc[-1]), day.index[-1]      # decided on end-of-day OI
                    else:
                        px, at = fc.price_at(day, t_chk)
                    trades.append(fc.trade_row(CHARGES, ets, at, side, epx, px, why, fc.lot(ets.date(), cfg.lot_mode)))
                    pos = None
                else:
                    pos = (side, ets, epx, stop, held)
        p = pcr.get(d, np.nan)
        if NEUTRAL_LO <= p <= NEUTRAL_HI:
            armed = True
        if pos is None and armed and i + 1 < len(days) and (p >= cfg.upper or p <= cfg.lower):
            nd = days[i + 1]
            nday = m1[m1.index.date == nd]
            px, at = fc.price_at(nday, pd.Timestamp(f'{nd} {cfg.entry_time}'))
            if px is not None:
                side = 1 if p >= cfg.upper else -1
                stop = px - side * cfg.atr_mult * atr[d]
                pos = (side, at, px, stop, 0)
                armed = False
                # the entry day is handled by the loop's next iteration (held becomes 1 there)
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
