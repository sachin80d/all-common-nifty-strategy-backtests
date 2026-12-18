"""Daily Supertrend flip → sell the monthly option just outside the Bollinger band — NIFTY monthly options, positional.

Rules (defaults in strategy.json): daily bars of the rolled NIFTY future (NIFTY_F1); Supertrend(ST_PERIOD 10,
ST_MULT 2) and Bollinger(BB_LEN 20, BB_STD 2) of the closes, read at the previous session's close. On the session after a flip, at
ENTRY_TIME (09:20): flip up → sell the first 50-point put strike below the lower band; flip down → the first call strike above the upper
band; the nearest monthly with ≥ MIN_DTE (10) calendar days left; 1 lot. Stop: the premium reaches 2 × (STOP_PCT 100 %) its entry
(pos_options.walk, the level or the worse open). Exit: the opposite flip (acted on at 09:20 the next session, where the new side is sold),
else EXIT_TIME (15:15) EXIT_SESSIONS_BEFORE (1) session before the expiry. After a stop, re-entry only on the next flip. The monthly comes
from the options lake, else the Dhan far-month lake / Black-76 estimate (est_pct per trade).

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
import pos_options as po                      # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'daily_supertrend_bb_outside_band_option_write'
    st_period: int = int(os.environ.get('ST_PERIOD', 10))
    st_mult: float = float(os.environ.get('ST_MULT', 2.0))
    bb_len: int = int(os.environ.get('BB_LEN', 20))
    bb_std: float = float(os.environ.get('BB_STD', 2.0))
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    min_dte: int = int(os.environ.get('MIN_DTE', 10))
    stop_pct: float = float(os.environ.get('STOP_PCT', 100))
    exit_sessions_before: int = int(os.environ.get('EXIT_SESSIONS_BEFORE', 1))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=90)) & (m1.index.date <= end)]
    dd = ta.daily(m1)
    sd, _ = ta.supertrend(dd, cfg.st_period, cfg.st_mult)
    mid, up, lo = ta.bbands(dd.Close, cfg.bb_len, cfg.bb_std)
    ddays = list(dd.index.date)
    days = fm.trading_days(start - datetime.timedelta(days=5), end + datetime.timedelta(days=45))
    fm.setup(days)
    mexp = fm.monthly_expiries(days)
    flips = []                                          # (act session, side, lower band, upper band)
    for i in range(1, len(dd) - 1):
        if sd.iloc[i] != sd.iloc[i - 1] and start <= ddays[i + 1] <= end:
            flips.append((ddays[i + 1], int(sd.iloc[i]), lo.iloc[i], up.iloc[i]))
    trades = []
    for n, (d, side, lb, ub) in enumerate(flips):
        E = next((e for e in mexp if (e - d).days >= cfg.min_dte), None)
        if E is None:
            continue
        typ = 'PE' if side > 0 else 'CE'
        K = int(np.floor((lb - 1e-9) / 50) * 50) if side > 0 else int(np.ceil((ub + 1e-9) / 50) * 50)
        ts = pd.Timestamp(f'{d} {cfg.entry_time}')
        e, _ = fm.quote(d, E, K, typ, ts)
        if e is None or e <= 0:
            print(f'  skipped {d}: no price for {K}{typ} {E}'); continue
        sess = [x for x in days if x <= E]
        t_end, why = pd.Timestamp(f'{sess[-1 - cfg.exit_sessions_before]} {cfg.exit_time}'), 'pre-expiry exit'
        if n + 1 < len(flips) and pd.Timestamp(f'{flips[n + 1][0]} {cfg.entry_time}') < t_end:
            t_end, why = pd.Timestamp(f'{flips[n + 1][0]} {cfg.entry_time}'), 'opposite flip'
        if t_end <= ts:
            continue
        s = f'{po.prefix(E)}{K}{typ}'
        fm.CTX[s] = E
        r = po.walk({'S': (s, -1)}, {'S': e}, ts, t_end, stop_value=e * (1 + cfg.stop_pct / 100), stop_reason='premium doubled', time_reason=why)
        if r is None:
            print(f'  skipped {d}: exit could not be priced'); continue
        held = [fm.EST[(x, s)][(fm.EST[(x, s)].index >= ts) & (fm.EST[(x, s)].index <= r['exit_ts'])]
                for x in po.sessions(d, r['exit_ts'].date()) if (x, s) in fm.EST]
        est = float(pd.concat(held).mean()) if held else np.nan
        qty = fc.lot(d, cfg.lot_mode)
        x = r['exit_px']['S']
        gross = (e - x) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=e * qty, buy=x * qty, orders=2, qty=qty)
        trades.append(dict(date=d, entry_time=ts, exit_time=r['exit_ts'], side='short', exit_reason=r['reason'], symbol=s, expiry=E, qty=qty,
                           orders=2, est_pct=round(100 * est, 1), entry_px=round(e, 2), exit_px=round(x, 2), gross_pnl=round(gross, 2),
                           slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2), margin=140_000))
        print(f"    {d} {s} {e:.1f} → {r['exit_ts']:%Y-%m-%d %H:%M} {x:.1f} {r['reason']} est {100 * est:.0f}%", flush=True)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    fc.cli(HERE, Config, run_period, note="next-monthly legs partly model-priced, see est_pct")
