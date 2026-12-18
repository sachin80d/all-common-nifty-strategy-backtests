"""Election counting day: long ATM straddle into the count, out on an IV spike or at 09:30 on the count morning — NIFTY monthly options.

Rules (defaults in strategy.json; MODE long_into_count, EXPIRY monthly): COUNT_DATES 2024-06-04 (general
election), 2025-11-14, 2026-05-04 (state counts) — the source's list. At ENTRY_TIME (15:15) ENTRY_SESSIONS_BEFORE (5) sessions before a count,
buy the ATM call and put (the 50-point strike nearest the parity forward) of the nearest monthly expiring after the count, 1 lot each. Exit:
the first minute the mean Black-76 IV of the two legs (minute closes, that minute's forward) reaches IV_EXIT (60) %, else COUNT_EXIT_TIME
(09:30) on the count day. The monthly comes from the options lake, else the Dhan far-month lake / Black-76 estimate. short_after_count is
not implemented.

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
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)

import far_month as fm                        # noqa: E402
from greeks import b76_iv                     # noqa: E402


@dataclass
class Config:
    name: str = 'election_result_event_vol_trade'
    count_dates: str = os.environ.get('COUNT_DATES', '2024-06-04,2025-11-14,2026-05-04')
    mode: str = os.environ.get('MODE', 'long_into_count')
    expiry: str = os.environ.get('EXPIRY', 'monthly')
    entry_sessions_before: int = int(os.environ.get('ENTRY_SESSIONS_BEFORE', 5))
    entry_time: str = os.environ.get('ENTRY_TIME', '15:15')
    iv_exit: float = float(os.environ.get('IV_EXIT', 60.0))
    count_exit_time: str = os.environ.get('COUNT_EXIT_TIME', '09:30')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    assert cfg.mode == 'long_into_count' and cfg.expiry == 'monthly'
    days = fm.trading_days(start - datetime.timedelta(days=10), end + datetime.timedelta(days=60))
    fm.setup(days)
    mexp = fm.monthly_expiries(days)
    trades = []
    for cd in sorted(datetime.date.fromisoformat(x) for x in cfg.count_dates.split(',') if x):
        cs = next((x for x in days if x >= cd), None)
        if cs is None or days.index(cs) < cfg.entry_sessions_before:
            continue
        d = days[days.index(cs) - cfg.entry_sessions_before]
        if not (start <= d <= end):
            continue
        E = next((e for e in mexp if e > cs), None)
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        ch = fm.chain_day(d, E)
        if ch.empty:
            print(f'  skipped {cd}: no chain'); continue
        F = fm.minute_state(ch, d, E).F.get(ts - pd.Timedelta(minutes=1), np.nan)
        if not np.isfinite(F):
            continue
        K = int(round(F / 50) * 50)
        pre = po.prefix(E)
        syms = {t: f'{pre}{K}{t}' for t in ('CE', 'PE')}
        fm.CTX.update({s: E for s in syms.values()})
        ent = {t: fm.quote(d, E, K, t, ts)[0] for t in syms}
        if any(v is None for v in ent.values()):
            continue
        t_end = pd.Timestamp(f'{cs} {cfg.count_exit_time}')
        out = None
        for x in [y for y in days if d <= y <= cs]:
            raw = fm.load_symbols(x, list(syms.values()))
            st = fm.minute_state(fm.chain_day(x, E), x, E)
            c, p = raw[syms['CE']].Close, raw[syms['PE']].Close
            for tb in c.index:
                tt = tb + pd.Timedelta(minutes=1)
                if tt <= ts or tt >= t_end:
                    continue
                Fm = st.F.get(tb, np.nan)
                if not np.isfinite(Fm) or tb not in p.index:
                    continue
                T = fm.years_left([tt], E)[0]
                iv = 50 * (b76_iv(Fm, K, T, float(c[tb]), 'CE') + b76_iv(Fm, K, T, float(p[tb]), 'PE'))
                if np.isfinite(iv) and iv >= cfg.iv_exit:
                    out = (tt, f'IV {cfg.iv_exit:g}%'); break
            if out:
                break
        out = out or (t_end, 'count morning')
        xd = out[0].date()
        X = {t: fm.quote(xd, E, K, t, out[0])[0] for t in syms}
        if any(v is None for v in X.values()):
            continue
        qty = fc.lot(d, cfg.lot_mode)
        Ein, Xout = sum(ent.values()), sum(X.values())
        gross = (Xout - Ein) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=Xout * qty, buy=Ein * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=out[0], side='long', exit_reason=out[1], count_day=cd, expiry=E, strike=K, qty=qty,
                           orders=4, entry_px=round(Ein, 2), exit_px=round(Xout, 2), gross_pnl=round(gross, 2), slippage=slip, brokerage=brk,
                           taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=round(Ein * qty)))
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period)
