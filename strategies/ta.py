"""Indicators shared by the per-strategy backtests (pandas in, pandas out, no lookahead: a value
at bar i uses bars ≤ i only; act on it from the next bar).

    import ta
    ta.ema(c, n); ta.sma(c, n); ta.rsi(c, n); ta.atr(b, n); ta.supertrend(b, n, mult)
    ta.adx(b, n) -> (adx, +di, -di); ta.bbands(c, n, k) -> (mid, up, lo); ta.macd(c, f, s, sig)
    ta.vwap(m1) (session); ta.heikin_ashi(b); ta.donchian(b, n) -> (hi, lo) of the n bars BEFORE i
    ta.daily(m1); ta.pivots(daily) -> previous-day floor pivots / CPR, indexed by the session they apply to
"""
import numpy as np
import pandas as pd


def sma(c, n):
    return c.rolling(n).mean()


def ema(c, n):
    return c.ewm(span=n, adjust=False).mean()


def wilder(x, n):
    return x.ewm(alpha=1 / n, adjust=False).mean()


def rsi(c, n=14):
    d = c.diff()
    up, dn = wilder(d.clip(lower=0), n), wilder((-d).clip(lower=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def true_range(b):
    pc = b.Close.shift()
    return pd.concat([b.High - b.Low, (b.High - pc).abs(), (b.Low - pc).abs()], axis=1).max(axis=1)


def atr(b, n=14):
    return wilder(true_range(b), n)


def supertrend(b, n=10, mult=3.0):
    """(+1/-1 trend, line) per bar."""
    h, l, c = b.High.values, b.Low.values, b.Close.values
    a = atr(b, n).values
    hl2 = (h + l) / 2
    up, lo = hl2 + mult * a, hl2 - mult * a
    d = np.ones(len(b), dtype=int)
    for i in range(1, len(b)):
        if c[i] > up[i - 1]:
            d[i] = 1
        elif c[i] < lo[i - 1]:
            d[i] = -1
        else:
            d[i] = d[i - 1]
            if d[i] > 0 and lo[i] < lo[i - 1]:
                lo[i] = lo[i - 1]
            if d[i] < 0 and up[i] > up[i - 1]:
                up[i] = up[i - 1]
    return pd.Series(d, index=b.index), pd.Series(np.where(d > 0, lo, up), index=b.index)


def adx(b, n=14):
    upm, dnm = b.High.diff(), -b.Low.diff()
    pdm = pd.Series(np.where((upm > dnm) & (upm > 0), upm, 0.0), index=b.index)
    ndm = pd.Series(np.where((dnm > upm) & (dnm > 0), dnm, 0.0), index=b.index)
    a = atr(b, n)
    pdi, ndi = 100 * wilder(pdm, n) / a, 100 * wilder(ndm, n) / a
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return wilder(dx, n), pdi, ndi


def bbands(c, n=20, k=2.0):
    m, s = c.rolling(n).mean(), c.rolling(n).std(ddof=0)
    return m, m + k * s, m - k * s


def macd(c, f=12, s=26, sig=9):
    line = ema(c, f) - ema(c, s)
    signal = ema(line, sig)
    return line, signal, line - signal


def vwap(m1):
    """Session VWAP on 1-min bars (typical price × volume), known at each bar's close."""
    tp = (m1.High + m1.Low + m1.Close) / 3
    v = m1.Volume.where(m1.Volume > 0, 1)
    g = m1.index.date
    return (tp * v).groupby(g).cumsum() / v.groupby(g).cumsum()


def heikin_ashi(b):
    hc = (b.Open + b.High + b.Low + b.Close) / 4
    ho = np.empty(len(b))
    ho[0] = (b.Open.iloc[0] + b.Close.iloc[0]) / 2
    for i in range(1, len(b)):
        ho[i] = (ho[i - 1] + hc.iloc[i - 1]) / 2
    ho = pd.Series(ho, index=b.index)
    return pd.DataFrame({'Open': ho, 'High': pd.concat([b.High, ho, hc], axis=1).max(axis=1),
                         'Low': pd.concat([b.Low, ho, hc], axis=1).min(axis=1), 'Close': hc})


def donchian(b, n=20):
    return b.High.rolling(n).max().shift(), b.Low.rolling(n).min().shift()


def daily(m1):
    g = m1.groupby(m1.index.date)
    d = pd.DataFrame({'Open': g.Open.first(), 'High': g.High.max(), 'Low': g.Low.min(), 'Close': g.Close.last()})
    if 'Volume' in m1:
        d['Volume'] = g.Volume.sum()
    d.index = pd.to_datetime(d.index)
    return d


def pivots(d):
    """Floor pivots and CPR from the previous session, indexed by the session they apply to."""
    p = d.shift()
    pp = (p.High + p.Low + p.Close) / 3
    bc = (p.High + p.Low) / 2
    tc = 2 * pp - bc
    return pd.DataFrame({'P': pp, 'BC': np.minimum(bc, tc), 'TC': np.maximum(bc, tc),
                         'R1': 2 * pp - p.Low, 'S1': 2 * pp - p.High, 'R2': pp + (p.High - p.Low), 'S2': pp - (p.High - p.Low),
                         'R3': p.High + 2 * (pp - p.Low), 'S3': p.Low - 2 * (p.High - pp),
                         'PDH': p.High, 'PDL': p.Low, 'PDC': p.Close})
