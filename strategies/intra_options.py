"""One session of NIFTY option bars for intraday backtests (raw 1-min bars, never resampled; a bar
labelled T covers [T, T+1min), so the price known at instant T is bar T's open or bar T-1's close).

    import intra_options as io
    day = io.Day(d)                 # nearest listed weekly (or io.Day(d, label=...)), its whole stored chain
    day.dte                         # calendar days to that contract's last session
    F = day.fwd(ts)                 # parity forward from the closes of the bar ending at ts
    k = day.atm(ts)                 # strike nearest F
    s = day.sym(k, 'CE'); px = day.at(s, ts)   # open of bar ts (or the next bar that traded)
    b = day.bars(s)                 # that symbol's OHLC
    io.short_leg_exit(b, entry, start, end, stop) / io.long_leg_exit(...)   # stop fills at the worse of stop / open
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


def sessions(start, end):
    return [d for d in sorted(lx()) if start <= d <= end and lx()[d]]


def last_session(label):
    ds = [d for d, v in lx().items() if label in v and d <= label]
    return max(ds) if ds else None


def prefix(label):
    return f"NIFTY{label.day:02d}{label.strftime('%b').upper()}{label.strftime('%y')}"


def labels_from(d, min_dte=0):
    """Listed expiry labels on session d whose last session is ≥ d + min_dte, nearest first."""
    return [l for l in lx().get(d, []) if (last_session(l) or l) >= d + datetime.timedelta(days=min_dte)]


class Day:
    def __init__(self, d, label=None, min_dte=0):
        self.d = d
        labs = [label] if label else labels_from(d, min_dte)
        self.label = labs[0] if labs else None
        self.ok = False
        if self.label is None:
            return
        self.expiry = last_session(self.label) or self.label
        self.dte = (self.expiry - d).days
        self.p = prefix(self.label)
        _, ch = lake_options.load_day(d, user_filters=[('symbol', '>=', self.p), ('symbol', '<', self.p + 'Z')])
        if ch.empty:
            return
        ch = ch[ch.symbol.str.startswith(self.p) & (ch.Close > 0)]
        self.ch = ch
        self.close = ch.pivot_table(index=ch.index, columns='symbol', values='Close')
        self.open = ch.pivot_table(index=ch.index, columns='symbol', values='Open')
        self.spot = ch.groupby(level=0).underlying_price.first()
        self.strikes = sorted({int(s[len(self.p):-2]) for s in ch.symbol})
        self.ok = len(self.close) > 0

    def sym(self, k, typ):
        return f'{self.p}{int(k)}{typ}'

    def fwd(self, ts, n=3):
        """Parity forward from the bar ending at ts (closes of bar ts−1min)."""
        t = ts - pd.Timedelta(minutes=1)
        if t not in self.close.index:
            prior = self.close.index[self.close.index <= t]
            if not len(prior):
                return None
            t = prior[-1]
        row = self.close.loc[t]
        s = self.spot.get(t, np.nan)
        ks = [k for k in self.strikes if self.sym(k, 'CE') in row and self.sym(k, 'PE') in row
              and np.isfinite(row[self.sym(k, 'CE')]) and np.isfinite(row[self.sym(k, 'PE')])]
        if not ks:
            return None
        ks = sorted(ks, key=lambda k: abs(k - s))[:n] if np.isfinite(s) else ks
        return float(np.median([k + row[self.sym(k, 'CE')] - row[self.sym(k, 'PE')] for k in ks]))

    def fwd_series(self, n=3):
        """Parity forward per bar close (index = bar label; known from that bar's end), ffilled."""
        if getattr(self, '_fs', None) is not None:
            return self._fs
        out = {}
        cols = set(self.close.columns)
        ks = [k for k in self.strikes if self.sym(k, 'CE') in cols and self.sym(k, 'PE') in cols]
        C = self.close[[self.sym(k, 'CE') for k in ks]].values
        P = self.close[[self.sym(k, 'PE') for k in ks]].values
        par = C - P + np.array(ks, float)[None, :]
        sp = self.spot.reindex(self.close.index).ffill().values
        near = np.abs(np.array(ks, float)[None, :] - sp[:, None]).argsort(axis=1)[:, :n]
        with np.errstate(all='ignore'):
            f = np.nanmedian(np.take_along_axis(par, near, axis=1), axis=1)
        self._fs = pd.Series(f, index=self.close.index).ffill()
        return self._fs

    def atm(self, ts, step=50):
        f = self.fwd(ts)
        if f is None:
            return None
        k = int(round(f / step) * step)
        return k if k in self.strikes else min(self.strikes, key=lambda x: abs(x - f))

    def at(self, s, ts, field='Open'):
        """The price at instant ts: bar ts's open, else the first bar after ts that session (None if none)."""
        tab = self.open if field == 'Open' else self.close
        if s not in tab:
            return None
        c = tab[s]
        c = c[(c.index >= ts)].dropna()
        return float(c.iloc[0]) if len(c) else None

    def bars(self, s):
        return self.ch[self.ch.symbol == s][['Open', 'High', 'Low', 'Close']].sort_index()


def short_leg_exit(b, entry, start, end, stop):
    """First bar in [start, end) whose high reaches stop → (fill = max(stop, open), ts); else None."""
    w = b[(b.index >= start) & (b.index < end)]
    hit = w[w.High >= stop]
    if hit.empty:
        return None
    return max(stop, float(hit.Open.iloc[0])), hit.index[0]


def long_leg_exit(b, entry, start, end, stop):
    w = b[(b.index >= start) & (b.index < end)]
    hit = w[w.Low <= stop]
    if hit.empty:
        return None
    return min(stop, float(hit.Open.iloc[0])), hit.index[0]


def price_at_or_before(b, ts):
    """The time-exit price at instant ts: bar ts's open, else the last close before ts."""
    x = b[b.index == ts]
    if len(x):
        return float(x.Open.iloc[0])
    p = b[b.index < ts]
    return float(p.Close.iloc[-1]) if len(p) else None
