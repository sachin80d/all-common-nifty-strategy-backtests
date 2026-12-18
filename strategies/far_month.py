"""Next-month (and current-month) NIFTY option bars for positional backtests that hold a monthly
contract for weeks: the options lake where it lists the contract, else the Dhan far-month lake
(`nsefo-lake dhan-far-month`, ATM±3 strikes), and a Black-76 estimate for minutes a held strike has no print.

Estimate: that minute's forward (put-call parity of the strikes present) and ATM straddle IV,
the bar's OHLC following NIFTY spot's own 1-min bar shifted by the forward's basis, plus the
smile's shape from the PREVIOUS session's bhavcopy (quadratic in log-moneyness, OTM closes with
volume), evaluated at the strike's current moneyness — nothing later than the minute priced.
Measured against real prints 200-1500 points from ATM: ~1 % median error in the money, a few
rupees out of it (forty-five-day-monthly-straddle/backtest.py's validation).

    import far_month as fm
    days = fm.trading_days(a, b); fm.setup(days)        # patches pos_options to use these bars
    fm.monthly_expiries(days); ch = fm.chain_day(d, E)  # merged 1-min chain (strike, typ columns)
    fm.CTX[symbol] = E                                   # before pos_options.walk on that symbol
    fm.EST[(d, symbol)]                                  # which minutes were estimated
    fm.quote(d, E, K, typ, ts)                           # (price at instant ts, estimated?)
"""
import datetime
import glob
import os
import sys
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fut_common as fc                       # noqa: E402
import pos_options as po                      # noqa: E402
from listed_expiries import options_lake_for_date  # noqa: E402
from nse_fo_bhavcopy import load_day as bhav_day   # noqa: E402
from nsefo_lake import config as lake_config  # noqa: E402
from nsefo_lake import options as lake_options  # noqa: E402

FAR_LAKE = lake_config.lake(lake_config.DHAN_FAR_MONTH)
MINUTES = pd.timedelta_range('09:15:00', '15:29:00', freq='1min')


# ── Calendar ───────────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=None)
def bhav(d):
    b = bhav_day(d) if d.weekday() < 5 else None
    return None if b is None else b[b.kind != 'FUT']


def trading_days(start, end):
    """Bhavcopy sessions, plus weekend special sessions (Budget days, DR drills) that the far-month
    lake holds (`nsefo-lake dhan-far-month --weekend`)."""
    out, d = [], start
    while d <= end:
        if bhav(d) is not None or (d.weekday() >= 5 and glob.glob(os.path.join(FAR_LAKE, f'date={d}', 'NIFTY_*.parquet'))):
            out.append(d)
        d += datetime.timedelta(days=1)
    return out


def monthly_expiries(days):
    """The month's last listed expiry, as listed on the latest session that still lists that month."""
    by_month = {}
    for d in days:
        if bhav(d) is None:
            continue
        ex = set(bhav(d).expiry)
        for ym in {(e.year, e.month) for e in ex}:
            by_month[ym] = max(e for e in ex if (e.year, e.month) == ym)
    return sorted(by_month.values())


# ── Merged chain: options lake (when it lists the contract) over the far-month lake ───
def _load(lake, d, prefix):
    if not glob.glob(os.path.join(lake, f'date={d}', 'NIFTY_*.parquet')):
        return pd.DataFrame()
    _, ch = lake_options.load_day(d, user_filters=[('symbol', '>=', prefix), ('symbol', '<', prefix + 'Z')], lake=lake)
    return ch[ch.symbol.str.startswith(prefix)] if not ch.empty else ch


@lru_cache(maxsize=6)
def chain_day(d, E):
    """Every stored 1-min bar of contract E on session d: options lake first, far-month lake fills."""
    p = po.prefix(E)
    main = [l for l in po.lx().get(d, []) if abs((l - E).days) <= 3]
    parts = []
    if main:
        m = _load(options_lake_for_date(d), d, po.prefix(main[0]))
        if not m.empty:
            parts.append(m.assign(symbol=p + m.symbol.str[len(po.prefix(main[0])):], src=0))
    for shift in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7):   # the far-month lake keeps the label listed on its day
        q = po.prefix(E + datetime.timedelta(days=shift))  # (a later-moved expiry keeps its old date, e.g. Apr 2025 24th → 30th)
        f = _load(FAR_LAKE, d, q)
        if not f.empty:
            parts.append(f.assign(symbol=p + f.symbol.str[len(q):], src=1))
            break
    if not parts:
        return pd.DataFrame()
    ch = pd.concat(parts)
    ch = ch[(ch.Close > 0) & (ch.Open > 0)]
    ch = ch.rename_axis('ts').reset_index().sort_values(['ts', 'symbol', 'src']).drop_duplicates(['ts', 'symbol'])
    ch['strike'] = ch.symbol.str[len(p):-2].astype(int)
    ch['typ'] = ch.symbol.str[-2:]
    return ch.set_index('ts')


# ── Black-76 (r = 0: the forward comes from undiscounted parity, so the model is consistent) ──
def b76(F, K, T, s, typ):
    sd = s * np.sqrt(T)
    d1 = (np.log(F / K) + sd * sd / 2) / sd
    c = F * norm.cdf(d1) - K * norm.cdf(d1 - sd)
    return c if typ == 'CE' else c - F + K


def implied_vol(px, F, K, T, typ):
    px, F, K, T = (np.asarray(x, float) for x in (px, F, K, T))
    lo, hi = np.full(px.shape, 1e-3), np.full(px.shape, 3.0)
    for _ in range(60):
        mid = (lo + hi) / 2
        up = b76(F, K, T, mid, typ) > px
        hi, lo = np.where(up, mid, hi), np.where(up, lo, mid)
    v = (lo + hi) / 2
    return np.where((v > 2e-3) & (v < 2.99), v, np.nan)


def years_left(ts, E):
    return ((pd.Timestamp(f'{E} 15:30') - pd.DatetimeIndex(ts)).total_seconds() / (365 * 86400)).values


@lru_cache(maxsize=64)
def smile(d, E):
    """Quadratic f(m) = a m² + b m + c, m = ln(K/F), fitted to the OTM IVs on session d's bhavcopy
    (closes with volume): (a, b, c, F − NIFTY's close that day). None if too few points."""
    b = bhav(d)
    if b is None:
        return None
    b = b[(b.expiry == E) & (b.close > 0)]
    w = b.pivot_table(index='strike', columns='kind', values='close')
    both = w.dropna()
    if both.empty:
        return None
    k0 = (both.CE - both.PE).abs().idxmin()
    F = float(k0 + both.CE[k0] - both.PE[k0])
    T = years_left([pd.Timestamp(f'{d} 15:30')], E)[0]
    o = b[(b.volume > 0) & (((b.kind == 'CE') & (b.strike >= F)) | ((b.kind == 'PE') & (b.strike < F)))]
    o = o[(o.strike / F - 1).abs() < 0.15]
    if len(o) < 5:
        return None
    iv = np.concatenate([implied_vol(g.close.values, F, g.strike.values, T, t) for t, g in o.groupby('kind')])
    m = np.concatenate([np.log(g.strike.values / F) for _, g in o.groupby('kind')])
    w8 = np.concatenate([np.sqrt(g.volume.values) for _, g in o.groupby('kind')])
    ok = np.isfinite(iv)
    if ok.sum() < 5:
        return None
    a, b1, c0 = np.polyfit(m[ok], iv[ok], 2, w=w8[ok])
    sc = SPOT.Close[SPOT.index.date == d]
    return a, b1, c0, (F - float(sc.iloc[-1])) if len(sc) else None


def minute_state(ch, d, E):
    """Per minute of session d: parity forward and ATM straddle IV from the bars present then."""
    idx = pd.Timestamp(d) + MINUTES
    w = ch.pivot_table(index=ch.index, columns=['strike', 'typ'], values='Close')
    if w.empty:
        return pd.DataFrame(index=idx, columns=['F', 'atm_iv'], dtype=float)
    ks = sorted({k for k, _ in w.columns if (k, 'CE') in w.columns and (k, 'PE') in w.columns})
    C = w.reindex(columns=pd.MultiIndex.from_product([ks, ['CE']])).droplevel(1, axis=1)
    P = w.reindex(columns=pd.MultiIndex.from_product([ks, ['PE']])).droplevel(1, axis=1)
    par = C - P + np.array(ks)
    spot = ch.groupby(level=0).underlying_price.first().reindex(w.index)
    near = np.abs(np.array(ks)[None, :] - spot.values[:, None]).argsort(axis=1)[:, :3]
    pv = par.values
    with np.errstate(all='ignore'):
        F = pd.Series(np.nanmedian(np.take_along_axis(pv, near, axis=1), axis=1), index=w.index)
    katm = np.array([min(ks, key=lambda k: abs(k - f)) if np.isfinite(f) else ks[0] for f in F])
    st = np.array([C.at[t, k] + P.at[t, k] for t, k in zip(w.index, katm)])
    T = years_left(w.index, E)
    Fv = F.values
    # straddle IV: bisection on b76(CE) + b76(PE) at strike katm
    lo, hi = np.full(len(st), 1e-3), np.full(len(st), 3.0)
    for _ in range(60):
        mid = (lo + hi) / 2
        up = (b76(Fv, katm, T, mid, 'CE') + b76(Fv, katm, T, mid, 'PE')) > st
        hi, lo = np.where(up, mid, hi), np.where(up, lo, mid)
    iv = pd.Series(np.where(np.isfinite(st) & np.isfinite(Fv), (lo + hi) / 2, np.nan), index=w.index)
    return pd.DataFrame({'F': F, 'atm_iv': iv}).reindex(idx).ffill()


# ── Leg bars for pos_options.walk: real prints, else the estimate ────────────────────
SPOT = fc.load('NIFTY')[['Open', 'High', 'Low', 'Close']]
EST = {}            # (session, symbol) -> boolean Series over the session's minutes, True = estimated
CTX = {}            # symbol -> expiry label (set per trade)


def load_symbols(d, symbols):
    out = {}
    for s in symbols:
        E = CTX[s]
        ch = chain_day(d, E)
        idx = pd.Timestamp(d) + MINUTES
        real = ch[ch.symbol == s][['Open', 'High', 'Low', 'Close']] if not ch.empty else pd.DataFrame(columns=['Open', 'High', 'Low', 'Close'], dtype=float)
        bars = real.reindex(idx)
        miss = bars.Close.isna()
        if miss.any() and not ch.empty:
            sm = smile(prev_session(d), E)
            ms = minute_state(ch, d, E)
            if sm and sm[3] is not None:                 # minutes before the session's first chain print
                ms['F'] = ms.F.fillna(SPOT.Close.reindex(idx) + sm[3])
                ms['atm_iv'] = ms.atm_iv.fillna(sm[2])
            K = int(s[len(po.prefix(E)):-2])
            m = np.log(K / ms.F.values)
            sig = ms.atm_iv.values + ((sm[0] * m * m + sm[1] * m) if sm else 0)
            T = years_left(idx, E)
            sp = SPOT.reindex(idx)
            basis = (ms.F - sp.Close).values
            px = {c: b76(np.where(np.isfinite(sp[c].values), sp[c].values + basis, ms.F.values), K, T, sig, s[-2:])
                  for c in ('Open', 'High', 'Low', 'Close')}
            est = pd.DataFrame({'Open': px['Open'], 'Close': px['Close'],
                                'High': np.fmax.reduce([px[c] for c in px]), 'Low': np.fmin.reduce([px[c] for c in px])}, index=idx)
            for c in ('Open', 'High', 'Low', 'Close'):
                bars.loc[miss, c] = est.loc[miss, c]
        EST[(d, s)] = miss & bars.Close.notna()
        out[s] = bars.dropna()
    return out


_DAYS = []


def prev_session(d):
    """The latest session before d with a bhavcopy."""
    i = np.searchsorted(_DAYS, d) - 1
    while i > 0 and bhav(_DAYS[i]) is None:
        i -= 1
    return _DAYS[i] if i >= 0 else d



def setup(days):
    """Route pos_options.walk through these bars and sessions."""
    global _DAYS
    _DAYS = days
    po.load_symbols = load_symbols
    po.sessions = lambda a, b: [d for d in days if a <= d <= b]


def quote(d, E, K, typ, ts):
    """Price of contract E strike K at instant ts (the open of bar ts): (price, estimated?) or (None, None)."""
    s = f'{po.prefix(E)}{int(K)}{typ}'
    CTX[s] = E
    b = load_symbols(d, [s])[s]
    at = b[b.index >= ts]
    if at.empty:
        return None, None
    return float(at.Open.iloc[0]), bool(EST[(d, s)].get(at.index[0], False))


def strike_for_delta(d, E, ts, target, typ, step=50):
    """The strike (multiple of step) whose Black-76 |delta| at instant ts is nearest target, using
    the minute's forward and ATM IV plus the previous session's smile (the same model as the
    estimates). Returns (K, delta, F) or (None, None, None)."""
    ch = chain_day(d, E)
    if ch.empty:
        return None, None, None
    ms = minute_state(ch, d, E)
    t = ts - pd.Timedelta(minutes=1)
    if t not in ms.index or not np.isfinite(ms.F.get(t, np.nan)):
        return None, None, None
    F, iv = float(ms.F[t]), float(ms.atm_iv[t])
    if not (np.isfinite(F) and np.isfinite(iv)):
        return None, None, None
    sm = smile(prev_session(d), E)
    T = years_left([ts], E)[0]
    ks = np.arange(round(F * 0.75 / step) * step, round(F * 1.25 / step) * step + step, step)
    m = np.log(ks / F)
    sig = iv + ((sm[0] * m * m + sm[1] * m) if sm else 0)
    sd = sig * np.sqrt(T)
    d1 = (np.log(F / ks) + sd * sd / 2) / sd
    dl = norm.cdf(d1) if typ == 'CE' else norm.cdf(d1) - 1
    if not np.isfinite(dl).any():
        return None, None, None
    i = int(np.nanargmin(np.abs(np.abs(dl) - target)))
    return int(ks[i]), float(dl[i]), F
