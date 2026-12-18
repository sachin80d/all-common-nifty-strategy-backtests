"""Shared engine for positional NIFTY option positions held across sessions on 1-minute bars.

    import pos_options as po
    chain = po.chain_at(ts, label)          # {strike: {'CE': px, 'PE': px}}, forward, spot at instant ts
    res = po.walk(legs, entry, t_entry, t_end, stop_value=..., target_value=...)

legs: {key: (symbol, sgn)}, sgn -1 short / +1 long; entry: {key: price}. The position's value is
the cost to close it, V = sum(-sgn × price) (a net-short position has V > 0). A stop fires when V
reaches stop_value, a target when V falls to target_value. Each session's first bar is checked
on the opens first, so an overnight gap fills at the opens. Otherwise the stop is tested on the
worst case of the bar (shorts at their highs, longs at their lows) and fills at max(level, V at
the opens), every leg at its bar close except the largest short, which takes the remainder
clipped to its own bar range; the target is tested on the best case and fills at the level the
same way. A bar that touches both is a stop. Zero prints are treated as missing; a missing bar
carries the last price forward (or the entry price). Time exit: the open of the t_end bar (the
last close before it if that bar is missing).
"""
import datetime
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from listed_expiries import listed_expiries, options_lake_for_date   # noqa: E402
from nsefo_lake import options as lake_options  # noqa: E402

_LX = None


def lx():
    global _LX
    if _LX is None:
        _LX = listed_expiries()
    return _LX


def prefix(label):
    return f"NIFTY{label.day:02d}{label.strftime('%b').upper()}{label.strftime('%y')}"


def expiry_day(label):
    """Last session the contract labelled `label` traded (a preponed expiry trades last before its label)."""
    ds = [d for d, v in lx().items() if label in v and d <= label]
    return max(ds) if ds else None


def sessions(start, end):
    return [d for d in sorted(lx()) if start <= d <= end and lx()[d]]


def load_symbols(d, symbols):
    raw, _ = lake_options.load_day(d, list(symbols))
    return raw


def chain_at(ts, label, field='Open'):
    """The stored chain of `label` at instant ts (bar ts's open by default): ({strike: {'CE','PE'}}, forward, spot)."""
    d = ts.date()
    p = prefix(label)
    _, ch = lake_options.load_day(d, user_filters=[('symbol', '>=', p), ('symbol', '<', p + 'Z')])
    if ch.empty:
        return {}, None, None
    bar = ts if field == 'Open' else ts - pd.Timedelta(minutes=1)
    at = ch[(ch.index == bar) & ch.symbol.str.startswith(p)]
    if at.empty:
        return {}, None, None
    out = {}
    for s, v in zip(at.symbol, at[field]):
        if v > 0:
            out.setdefault(int(s[len(p):-2]), {})[s[-2:]] = float(v)
    spot = float(at.underlying_price.iloc[0])
    near = sorted((k for k in out if len(out[k]) == 2), key=lambda k: abs(k - spot))[:3]
    fwd = float(np.median([k + out[k]['CE'] - out[k]['PE'] for k in near])) if near else None
    return out, fwd, spot


def iv_at(ts, label, k):
    """Mean of the archive's IV column for the CE and PE at strike k, bar ts (None if missing)."""
    d = ts.date()
    p = prefix(label)
    raw = load_symbols(d, [f'{p}{k}CE', f'{p}{k}PE'])
    v = []
    for s in (f'{p}{k}CE', f'{p}{k}PE'):
        b = raw.get(s)
        if b is not None and 'IV' in b and ts in b.index and np.isfinite(b.IV[ts]) and b.IV[ts] > 0:
            v.append(float(b.IV[ts]))
    return float(np.mean(v)) if len(v) == 2 else None


def _fill(cols, legs, i, level, value_open, worse):
    """Exit prices making the position worth `level` on bar i (or its open value if that is worse)."""
    target = max(level, value_open) if worse else min(level, value_open)
    px = {k: float(cols[k].Close.iloc[i]) for k in legs}
    shorts = [k for k in legs if legs[k][1] < 0] or list(legs)
    big = max(shorts, key=lambda k: px[k])
    rest = sum(px[k] * -legs[k][1] for k in legs if k != big)
    px[big] = float(np.clip((target - rest) / -legs[big][1], cols[big].Low.iloc[i], cols[big].High.iloc[i]))
    return px


def walk(legs, entry, t_entry, t_end, stop_value=None, target_value=None, stop_reason='stop', target_reason='target',
         time_reason='time', on_opens=False):
    """Returns dict(exit_px, exit_ts, reason, worst_value, missing_days) or None when t_end can't be priced.
    on_opens=True tests stop / target on each minute's open value only (all legs at their opens, filled there) — for
    multi-leg spreads, where summing the legs' highs and lows of one minute builds a value that never traded."""
    syms = [s for s, _ in legs.values()]
    worst, missing = 0.0, 0
    last = dict(entry)
    for day in sessions(t_entry.date(), t_end.date()):
        raw = load_symbols(day, syms)
        lo = t_entry if day == t_entry.date() else pd.Timestamp(f'{day} 09:15')
        hi = t_end if day == t_end.date() else pd.Timestamp(f'{day} 15:30')
        bars = {}
        for k, (s, _) in legs.items():
            b = raw.get(s)
            b = b[(b.index >= lo) & (b.index < hi)][['Open', 'High', 'Low', 'Close']].where(lambda x: x > 0) if b is not None else None
            bars[k] = b if b is not None else pd.DataFrame(columns=['Open', 'High', 'Low', 'Close'], dtype=float)
        idx = sorted(set().union(*[b.index for b in bars.values()]))
        if not idx:
            missing += 1
            continue
        cols = {}
        for k, b in bars.items():
            c = b.reindex(idx).ffill()
            cols[k] = c.fillna({f: last[k] for f in ('Open', 'High', 'Low', 'Close')})
        sgn = {k: legs[k][1] for k in legs}
        def val(i, f_short, f_long):
            return sum(-sgn[k] * cols[k][f_short if sgn[k] < 0 else f_long].iloc[i] for k in legs)
        for i, ts in enumerate(idx):
            v_open = val(i, 'Open', 'Open')
            if i == 0:
                if stop_value is not None and v_open >= stop_value:
                    return dict(exit_px={k: float(cols[k].Open.iloc[i]) for k in legs}, exit_ts=ts, reason=stop_reason, worst_value=max(worst, v_open), missing_days=missing)
                if target_value is not None and v_open <= target_value:
                    return dict(exit_px={k: float(cols[k].Open.iloc[i]) for k in legs}, exit_ts=ts, reason=target_reason, worst_value=worst, missing_days=missing)
            if on_opens:
                worst = max(worst, v_open)
                if stop_value is not None and v_open >= stop_value:
                    return dict(exit_px={k: float(cols[k].Open.iloc[i]) for k in legs}, exit_ts=ts, reason=stop_reason, worst_value=worst, missing_days=missing)
                if target_value is not None and v_open <= target_value:
                    return dict(exit_px={k: float(cols[k].Open.iloc[i]) for k in legs}, exit_ts=ts, reason=target_reason, worst_value=worst, missing_days=missing)
                continue
            v_worst, v_best = val(i, 'High', 'Low'), val(i, 'Low', 'High')
            worst = max(worst, v_worst)
            if stop_value is not None and v_worst >= stop_value:
                return dict(exit_px=_fill(cols, legs, i, stop_value, v_open, True), exit_ts=ts, reason=stop_reason, worst_value=worst, missing_days=missing)
            if target_value is not None and v_best <= target_value:
                return dict(exit_px=_fill(cols, legs, i, target_value, v_open, False), exit_ts=ts, reason=target_reason, worst_value=worst, missing_days=missing)
        last = {k: float(cols[k].Close.iloc[-1]) for k in legs}
    # time exit at t_end
    raw = load_symbols(t_end.date(), syms)
    px = {}
    for k, (s, _) in legs.items():
        b = raw.get(s)
        if b is None:
            return None
        b = b[b.Close > 0]
        at = b[b.index == t_end]
        if len(at):
            px[k] = float(at.Open.iloc[0])
        else:
            prev = b[(b.index < t_end) & (b.index.date == t_end.date())]
            if prev.empty:
                return None
            px[k] = float(prev.Close.iloc[-1])
    return dict(exit_px=px, exit_ts=t_end, reason=time_reason, worst_value=worst, missing_days=missing)
