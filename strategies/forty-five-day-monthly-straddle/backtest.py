"""Monthly short straddle, 45 DTE in → 50% target / 100% stop / 21 DTE out — NIFTY.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME (15:00) on the first trading day on which a monthly expiry is ENTRY_DTE ±
            DTE_WINDOW (45 ± 3) calendar days away, when no position is open (one per monthly). Sell
            the call and the put of that monthly at the "premium-balanced" strike: of two candidates
            — NIFTY_F1 (the near-month future, close of the bar ending at ENTRY_TIME) rounded to the
            nearest listed strike, and the chain's own put-call-parity ATM — the one with the smaller
            |call − put| premium wins. 1 lot each.
    Exits : the position's cost to close falls to (1 − PROFIT_PCT%) of the credit (target) or rises
            to (1 + LOSS_PCT%) of it (stop), checked every minute of the hold (pos_options.walk:
            a stop fills at the level or the worse open, never at a stale trigger); otherwise
            EXIT_TIME on the last trading day with at least EXIT_DTE calendar days to expiry (a session
            with no EXIT_TIME bar, e.g. a Diwali evening session, counts as a holiday).
    The faithful 45-DTE form is traded throughout (the source's LATE_ENTRY_FALLBACK exists only for
    its own data gap, and it says the fallback never triggers on full data).

Data. At 45 DTE the contract is the NEXT monthly, which the options lake does not hold until the
current monthly expires (~3 weeks into the hold). That part comes from the Dhan far-month lake
(dhan_far_month.py: MONTH/2, strikes ATM−3..ATM+3 around spot each minute, labelled with the
bhavcopy's expiry). From the day the contract becomes the current monthly the options lake is
used (its full stored chain). Monthly expiries are the bhavcopy's (the month's last listed one).

Missing minutes. A held strike leaves Dhan's ±3 band whenever spot moves ~150+ points, so many
minutes of the far-month part have no print for it. Those minutes are priced with Black-76, as
bars from: that minute's forward (put-call parity of the strikes present at that minute; the
bar's open/high/low/close follow NIFTY spot's own 1-min bar, shifted by that forward's basis) and
ATM volatility (the straddle at the strike nearest that forward), plus the smile's shape from the
PREVIOUS session's bhavcopy (a quadratic in log-moneyness fitted to out-of-the-money closes with
volume, evaluated at the strike's current moneyness, relative to its own ATM value) — nothing
later than the minute being priced is used (minutes before the session's first chain print take
that bhavcopy's forward basis to NIFTY and its ATM IV). Every trade reports the share of its held minutes
that were estimated (est_pct) and whether its exit bar was (exit_est).

    python backtest.py 2021-10-01 2026-10-30   # dates bound the entry day
"""
import argparse
import datetime
import glob
import json
import os
import sys
from dataclasses import dataclass, asdict
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import pos_options as po                      # noqa: E402
from listed_expiries import options_lake_for_date  # noqa: E402
from nse_fo_bhavcopy import load_day as bhav_day   # noqa: E402
from costs import strategy_charges, trade_costs   # noqa: E402
from nsefo_lake import options as lake_options  # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'monthly_short_straddle_45dte_50pt_21dte'
    entry_time: str = os.environ.get('ENTRY_TIME', '15:00')
    entry_dte: int = int(os.environ.get('ENTRY_DTE', 45))
    dte_window: int = int(os.environ.get('DTE_WINDOW', 3))
    profit_pct: float = float(os.environ.get('PROFIT_PCT', 50))
    loss_pct: float = float(os.environ.get('LOSS_PCT', 100))
    exit_dte: int = int(os.environ.get('EXIT_DTE', 21))
    exit_time: str = os.environ.get('EXIT_TIME', '15:00')
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


from far_month import (FAR_LAKE, MINUTES, bhav, trading_days, monthly_expiries, chain_day, b76, years_left,  # noqa: E402
                       smile, minute_state, load_symbols, SPOT, EST, CTX, prev_session)
import far_month as fm                        # noqa: E402


# ── Strategy ───────────────────────────────────────────────────────────────────────────
def pick_strike(ch, ts, f1):
    at = ch[ch.index == ts]
    px = {(k, t): v for k, t, v in zip(at.strike, at.typ, at.Open)}
    ks = sorted(k for k in {k for k, _ in px} if (k, 'CE') in px and (k, 'PE') in px)
    if not ks:
        return None, None
    spot = float(at.underlying_price.iloc[0])
    near = sorted(ks, key=lambda k: abs(k - spot))[:3]
    fwd = float(np.median([k + px[(k, 'CE')] - px[(k, 'PE')] for k in near]))
    cands = {min(ks, key=lambda k: abs(k - f1)), min(ks, key=lambda k: abs(k - fwd))}
    k = min(cands, key=lambda k: abs(px[(k, 'CE')] - px[(k, 'PE')]))
    return k, {'CE': px[(k, 'CE')], 'PE': px[(k, 'PE')]}


def run_period(cfg, start, end):
    days = trading_days(start - datetime.timedelta(days=10), end + datetime.timedelta(days=60))
    fm.setup(days)
    f1 = fc.load('NIFTY_F1').Close
    trades, skips, free_from = [], [], start
    for E in monthly_expiries(days):
        win = [d for d in days if abs((E - d).days - cfg.entry_dte) <= cfg.dte_window and d >= free_from and start <= d <= end]
        if not win:
            continue
        d = win[0]
        xd = [x for x in days if (E - x).days >= cfg.exit_dte and pd.Timestamp(f'{x} {cfg.exit_time}') in SPOT.index]
        t_entry, t_exit = pd.Timestamp(f'{d} {cfg.entry_time}'), pd.Timestamp(f'{xd[-1]} {cfg.exit_time}')
        if xd[-1] > days[-1] - datetime.timedelta(days=1) or t_exit <= t_entry:
            skips.append((d, 'exit beyond the data')); continue
        fb = f1[f1.index == t_entry - pd.Timedelta(minutes=1)]
        ch = chain_day(d, E)
        if fb.empty or ch.empty:
            skips.append((d, 'no NIFTY_F1 bar or no chain at entry')); continue
        K, entry = pick_strike(ch, t_entry, float(fb.iloc[0]))
        if K is None:
            skips.append((d, 'no strike with both legs at entry')); continue
        p = po.prefix(E)
        legs = {'CE': (f'{p}{K}CE', -1), 'PE': (f'{p}{K}PE', -1)}
        CTX.update({s: E for s, _ in legs.values()})
        credit = entry['CE'] + entry['PE']
        r = po.walk(legs, entry, t_entry, t_exit, stop_value=credit * (1 + cfg.loss_pct / 100),
                    target_value=credit * (1 - cfg.profit_pct / 100), time_reason=f'{cfg.exit_dte} DTE exit')
        if r is None:
            skips.append((d, 'exit could not be priced')); continue
        held = [EST[(x, s)][(EST[(x, s)].index >= t_entry) & (EST[(x, s)].index <= r['exit_ts'])]
                for x in po.sessions(d, r['exit_ts'].date()) for s, _ in legs.values() if (x, s) in EST]
        est_pct = float(pd.concat(held).mean()) if held else np.nan
        exit_est = any(EST.get((r['exit_ts'].date(), s), pd.Series(dtype=bool)).get(r['exit_ts'], False) for s, _ in legs.values())
        qty = fc.lot(d, cfg.lot_mode)
        gross = sum(entry[k] - r['exit_px'][k] for k in legs) * qty
        brk, tax, slip = trade_costs(CHARGES, d, sell=credit * qty, buy=sum(r['exit_px'].values()) * qty, orders=4, qty=qty)
        trades.append(dict(date=d, entry_time=t_entry, exit_time=r['exit_ts'], side='short', exit_reason=r['reason'], expiry=E,
                           dte=(E - d).days, strike=K, f1=float(fb.iloc[0]), qty=qty, lot_size=qty, orders=4,
                           ce_entry=entry['CE'], pe_entry=entry['PE'], ce_exit=round(r['exit_px']['CE'], 2), pe_exit=round(r['exit_px']['PE'], 2),
                           entry_px=round(credit, 2), exit_px=round(sum(r['exit_px'].values()), 2),
                           est_pct=round(100 * est_pct, 1), exit_est=exit_est,
                           gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                           net_pnl=round(gross - slip - brk - tax, 2), margin=round(0.14 * K * qty)))
        free_from = r['exit_ts'].date() + datetime.timedelta(days=1)
        print(f"    {d} → {r['exit_ts']:%Y-%m-%d %H:%M} {E} K={K} credit {credit:.1f} exit {sum(r['exit_px'].values()):.1f} "
              f"{r['reason']} gross ₹{gross:,.0f} est {100 * est_pct:.0f}%{' (exit bar estimated)' if exit_est else ''}", flush=True)
    for d, why in skips:
        print(f'  skipped {d}: {why}')
    return pd.DataFrame(trades)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('start', nargs='?', default='2021-10-01')
    ap.add_argument('end', nargs='?', default='2026-10-30')
    a = ap.parse_args()
    cfg = Config()
    print(f'{cfg.name}: {asdict(cfg)}')
    out_dir = os.path.join(HERE, 'trade_logs')
    start, end = datetime.date.fromisoformat(a.start), datetime.date.fromisoformat(a.end)
    df = run_period(cfg, start, end)
    if not df.empty:
        print(f'  estimated share of held leg-minutes: median {df.est_pct.median():.0f}%, mean {df.est_pct.mean():.0f}% | '
              f'exits on an estimated bar: {int(df.exit_est.sum())} of {len(df)}')
    fc.report(df, cfg.name, start, end, out_dir, note='far-month legs partly model-priced, see est_pct', run_tag=cfg.run_tag)


if __name__ == '__main__':
    main()
