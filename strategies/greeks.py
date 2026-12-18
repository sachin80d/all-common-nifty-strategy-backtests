"""Black-76 delta from an option's own price, on the forward, r = 0 — the same in every data
era (the archive's Delta / IV columns are missing in the Dhan backfill and from Aug 2026).

    from greeks import b76_delta, years_to
    d = b76_delta(F, K, years_to(ts, expiry), price, 'CE')
"""
import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm


def _b76(F, K, T, v, typ):
    d1 = (math.log(F / K) + v * v * T / 2) / (v * math.sqrt(T)); d2 = d1 - v * math.sqrt(T)
    px = F * norm.cdf(d1) - K * norm.cdf(d2) if typ == 'CE' else K * norm.cdf(-d2) - F * norm.cdf(-d1)
    return px, d1


def b76_delta(F, K, T, price, typ):
    intrinsic = max(0.0, F - K) if typ == 'CE' else max(0.0, K - F)
    if price <= intrinsic + 1e-6 or T <= 0:
        return np.nan
    try:
        v = brentq(lambda s: _b76(F, K, T, s, typ)[0] - price, 1e-4, 5.0)
    except ValueError:
        return np.nan
    d1 = _b76(F, K, T, v, typ)[1]
    return norm.cdf(d1) if typ == 'CE' else norm.cdf(d1) - 1


def years_to(ts, expiry):
    """Calendar years from ts to 15:30 on the expiry day."""
    return max((pd.Timestamp(f'{expiry} 15:30') - ts).total_seconds(), 60) / (365 * 86400)


def b76_iv(F, K, T, price, typ):
    """Black-76 implied vol (annualised, decimal) from the option's price; NaN if none fits."""
    intrinsic = max(0.0, F - K) if typ == 'CE' else max(0.0, K - F)
    if price <= intrinsic + 1e-6 or T <= 0:
        return np.nan
    try:
        return brentq(lambda s: _b76(F, K, T, s, typ)[0] - price, 1e-4, 5.0)
    except ValueError:
        return np.nan
