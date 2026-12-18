"""Monthly put write on a 5/10 EMA cross with IV percentile > 50 — NIFTY, positional.

Rules (defaults in strategy.json):
    Signal: EMA(5) of the daily future close crosses above EMA(10) at a session's close, and the ATM
            IV at that session's SCAN_TIME (15:15) — nearest expiry with ≥ IV_MIN_DTE (7) days, mean of
            the ATM call / put Black-76 IVs — is above the IVP_THRESHOLD (50) th percentile of the
            previous LOOKBACK_DAYS (252) samples (needs MIN_IV_DAYS 40).
    Entry : ENTRY_TIME (09:20) next session: sell the PUT_DELTA (0.30) put of the nearest monthly
            with ≥ MIN_DTE (15) calendar days left. One position at a time.
    Exits : target TP_PCT (80) % of the credit, stop at a loss of SL_PCT (100) % (pos_options.walk:
            1-min bars, realistic fills); else EXIT_TIME (15:15) on the first session ≥ HOLD_DAYS (15)
            calendar days after entry, or the expiry session if earlier.

The monthly 15+ days out is often the next monthly, which the options lake does not hold: its bars
come from the far-month lake, with model estimates where the strike has no print (far_month.py;
the source's LATE_FALLBACK is not needed). est_pct / entry_est record how much was estimated.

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
import ta                                     # noqa: E402
from greeks import b76_iv, years_to           # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'monthly_put_write_ema_cross_ivp50_15day_exit'
    ivp_threshold: float = float(os.environ.get('IVP_THRESHOLD', 50))
    lookback_days: int = int(os.environ.get('LOOKBACK_DAYS', 252))
    min_iv_days: int = int(os.environ.get('MIN_IV_DAYS', 40))
    iv_min_dte: int = int(os.environ.get('IV_MIN_DTE', 7))
    scan_time: str = os.environ.get('SCAN_TIME', '15:15')
    entry_time: str = os.environ.get('ENTRY_TIME', '09:20')
    put_delta: float = float(os.environ.get('PUT_DELTA', 0.3))
    min_dte: int = int(os.environ.get('MIN_DTE', 15))
    tp_pct: float = float(os.environ.get('TP_PCT', 80))
    sl_pct: float = float(os.environ.get('SL_PCT', 100))
    hold_days: int = int(os.environ.get('HOLD_DAYS', 15))
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    fast: int = 5
    slow: int = 10
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def atm_iv(d, ts, min_dte):
    day = io.Day(d, min_dte=min_dte)
    if not day.ok:
        return np.nan
    F, k = day.fwd(ts), day.atm(ts)
    if F is None:
        return np.nan
    T = years_to(ts, day.expiry)
    v = [b76_iv(F, k, T, p, t) for t in ('CE', 'PE') for p in [day.at(day.sym(k, t), ts - pd.Timedelta(minutes=1), 'Close')] if p]
    v = [x for x in v if np.isfinite(x)]
    return float(np.mean(v)) if v else np.nan


def run_period(cfg, start, end):
    days = fm.trading_days(start - datetime.timedelta(days=420), end + datetime.timedelta(days=45))
    fm.setup(days)
    m1, _ = fc.load_adjusted()
    dc = m1.groupby(m1.index.date).Close.last()
    cross = (ta.ema(dc, cfg.fast) > ta.ema(dc, cfg.slow)) & (ta.ema(dc, cfg.fast).shift() <= ta.ema(dc, cfg.slow).shift())
    monthly = fm.monthly_expiries(days)
    ivs, trades, free_from = {}, [], start
    for d in [x for x in days if x <= end]:
        if d.weekday() >= 5:
            continue
        ivs[d] = atm_iv(d, pd.Timestamp(f'{d} {cfg.scan_time}'), cfg.iv_min_dte)
        if d < free_from or not cross.get(d, False):
            continue
        hist = [v for x, v in ivs.items() if x < d and np.isfinite(v)][-cfg.lookback_days:]
        if len(hist) < cfg.min_iv_days or not np.isfinite(ivs[d]) or 100 * np.mean(np.array(hist) < ivs[d]) <= cfg.ivp_threshold:
            continue
        nxt = [x for x in days if x > d]
        if not nxt:
            break
        e_day = nxt[0]
        E = next((m for m in monthly if (m - e_day).days >= cfg.min_dte), None)
        ts = pd.Timestamp(f'{e_day} {cfg.entry_time}')
        K, dl, F = fm.strike_for_delta(e_day, E, ts, cfg.put_delta, 'PE') if E else (None, None, None)
        if K is None:
            print(f'  skipped {e_day}: no chain for {E}'); continue
        e, e_est = fm.quote(e_day, E, K, 'PE', ts)
        if e is None or e <= 0:
            print(f'  skipped {e_day}: no price'); continue
        sym = f'{po.prefix(E)}{K}PE'
        xd = [x for x in days if (x - e_day).days >= cfg.hold_days and x.weekday() < 5]
        last = max(x for x in days if x <= E)
        x_day = min(xd[0], last) if xd else last
        t_end = pd.Timestamp(f'{x_day} {cfg.exit_time}')
        r = po.walk({'P': (sym, -1)}, {'P': e}, ts, t_end, stop_value=e * (1 + cfg.sl_pct / 100),
                    target_value=e * (1 - cfg.tp_pct / 100), time_reason='15-day exit' if x_day < last else 'expiry')
        if r is None:
            print(f'  skipped {e_day}: exit could not be priced'); continue
        held = [fm.EST[(x, sym)][(fm.EST[(x, sym)].index >= ts) & (fm.EST[(x, sym)].index <= r['exit_ts'])]
                for x in po.sessions(e_day, r['exit_ts'].date()) if (x, sym) in fm.EST]
        xp = r['exit_px']['P']
        qty = fc.lot(e_day, cfg.lot_mode)
        gross = (e - xp) * qty
        brk, tax, slip = trade_costs(CHARGES, e_day, sell=e * qty, buy=xp * qty, orders=2, qty=qty)
        trades.append(dict(date=e_day, entry_time=ts, exit_time=r['exit_ts'], side='short', exit_reason=r['reason'], expiry=E, strike=K,
                           delta=round(dl, 3), qty=qty, orders=2, entry_px=round(e, 2), exit_px=round(xp, 2), entry_est=e_est,
                           est_pct=round(100 * float(pd.concat(held).mean()), 1) if held else np.nan,
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2),
                           margin=140_000))
        free_from = r['exit_ts'].date() + datetime.timedelta(days=1)
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period, note='next-monthly legs partly model-priced, see est_pct')
