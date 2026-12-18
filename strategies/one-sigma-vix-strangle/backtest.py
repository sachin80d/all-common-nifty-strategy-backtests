"""VIX implied-move strangle — NIFTY monthly short strangle about two weeks before expiry.

Rules (defaults in strategy.json):
    Entry : ENTRY_TIME on the first trading day with ENTRY_CAL_DTE or fewer calendar days left
            to the monthly expiry (and at least MIN_DTE), once per monthly contract.
    Strikes (METHOD):
        vix_sd   : move = F × VIX/100 × sqrt(days left / 365) × SD_MULT, VIX = India VIX at the
                   previous close, F = the month's own future. Sell the first listed call strike
                   at or above F + move and the first put strike at or below F − move.
        straddle : move = the ATM call + put premium, same rounding.
        delta    : the call and put whose |delta| is closest to DELTA_TARGET.
    Stop  : none by default; STOP_MULT > 0 closes both legs once the loss reaches STOP_MULT ×
            the credit (checked on 1-min closes of both legs, every session of the hold).
    Exit  : EXIT_TIME on the monthly expiry day.

Execution model (1-minute raw option bars from the options lake, never resampled; a bar
labelled T covers [T, T+1min)):
    F       : NIFTY_F1 (the near-month future, which is this monthly contract ≤15 days out) at the
              close of the bar ending at ENTRY_TIME — known at ENTRY_TIME.
    Prices  : the open of the ENTRY_TIME / EXIT_TIME bar (last traded price at that instant).
    Missing : the 2026-08+ live-downloaded lake stores only a band of strikes around each day's
              spot. A short strike that has drifted beyond that band and is out of the money on
              expiry day is priced at OTM_EXPIRY_PX (one tick) and flagged *_exit_est. If the
              expiring contract is absent from the archive altogether on its last day (e.g.
              NIFTY29JUN23, preponed to 2023-06-28), each leg exits at intrinsic value from NIFTY
              spot at EXIT_TIME, also flagged. Anything else missing skips the trade with a reason.

Full run (dates are the monthly expiries' range, inclusive; defaults 2021-10-01 → 2026-09-30):
    python backtest.py 2021-10-01 2026-09-30
"""
import argparse
import datetime
import glob
import json
import math
import os
import sys
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from nsefo_lake import options as lake_options  # noqa: E402
from nsefo_lake.bars import load_bars  # noqa: E402
from nsefo_lake.expiries import future_expiries, option_expiries  # noqa: E402
from nsefo_lake.options import option_days  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from costs import strategy_charges, trade_costs   # noqa: E402
CHARGES = strategy_charges(HERE)

# ── Data lake ────────────────────────────────────────────────────────────────────────
def trading_days(start, end):
    return [d for d in option_days('NIFTY') if start <= d <= end]


def _as_date(e):
    return e.date() if isinstance(e, datetime.datetime) else e


_FUT_EXPIRIES = sorted({_as_date(e) for e in future_expiries()})
_OPT_LAST_IN_MONTH = {}
for _e in sorted({_as_date(e) for e in option_expiries()}):
    _OPT_LAST_IN_MONTH[(_e.year, _e.month)] = _e


def _contract_listed(d, exp):
    p = symbol_prefix(exp)
    _, df = lake_options.load_day(d, user_filters=[('symbol', '>=', p), ('symbol', '<', p + 'Z')],
                                              timestamp=pd.Timestamp(f'{d} 15:15'))
    return not df.empty


def monthly_expiries(start, end, days):
    """The monthly contract that actually traded each month. Neither expiry list is right every
    month (options list: 2026-03-31, a holiday; futures list: 2025-04-24 / 2025-09-25, while the
    options monthly was the 30th; both: 2023-06-29, preponed to the 28th), so try the options
    list's last expiry in the month, then the futures expiry, then the last trading day before
    them in that month, keeping the first whose contract exists in the archive on that day."""
    out = []
    for f in _FUT_EXPIRIES:
        if not start <= f <= end:
            continue
        cands = [c for c in (_OPT_LAST_IN_MONTH.get((f.year, f.month)), f) if c]
        cands += sorted((d for d in days if d.year == f.year and d.month == f.month and d < max(cands)), reverse=True)[:3]
        out.append(next((c for c in dict.fromkeys(cands) if c in days and _contract_listed(c, c)), f))
    return out
# The contract is named by its symbol date; a preponed expiry (e.g. NIFTY29JUN23, last traded
# 2023-06-28) is closed on the last trading day on or before it — see run_contract().


def symbol_prefix(exp):
    return f"NIFTY{exp.day:02d}{exp.strftime('%b').upper()}{exp.strftime('%y')}"


# ── Config ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Config:
    name: str = 'monthly_short_strangle_vix_implied_move'
    entry_time: str = os.environ.get('ENTRY_TIME', '15:15')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    entry_cal_dte: int = int(os.environ.get('ENTRY_CAL_DTE', 15))
    min_dte: int = int(os.environ.get('MIN_DTE', 3))
    method: str = os.environ.get('METHOD', 'vix_sd')                   # 'vix_sd' | 'straddle' | 'delta'
    sd_mult: float = float(os.environ.get('SD_MULT', 1.0))
    delta_target: float = float(os.environ.get('DELTA_TARGET', 0.3))
    stop_mult: float = float(os.environ.get('STOP_MULT', 0.0))
    num_lots: int = int(os.environ.get('NUM_LOTS', 1))                 # 1 lot; the page scales to other lot counts
    lot_size: int = int(os.environ.get('LOT_SIZE', 65))                # NIFTY lot size
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')                # 'fixed' | 'site' (75 before 2025-12-31, then 65)
    otm_expiry_px: float = float(os.environ.get('OTM_EXPIRY_PX', 0.05))
    margin_per_lot_pre2025: int = 75_000                               # approximate naked-straddle margin per lot
    margin_per_lot_2025: int = 120_000
    run_tag: str = os.environ.get('RUN_TAG', '')


def lot_for(d, cfg):
    if cfg.lot_mode == 'site':
        return 75 if d < datetime.date(2025, 12, 31) else 65
    return cfg.lot_size


def margin_for(year, cfg):
    return (cfg.margin_per_lot_2025 if year >= 2025 else cfg.margin_per_lot_pre2025) * cfg.num_lots


# ── Market data ────────────────────────────────────────────────────────────────────────
def load_underlyings(start, end):
    lo = start - datetime.timedelta(days=15)                   # 10 sessions of warm-up
    fut, vix, spot = (load_bars(s, lo, end, session_only=True) for s in ('NIFTY_F1', 'INDIAVIX', 'NIFTY'))
    vix_close = vix.groupby(vix.index.date)['Close'].last()
    return fut, vix_close, spot


def load_chain(d, exp):
    p = symbol_prefix(exp)
    _, df = lake_options.load_day(d, user_filters=[('symbol', '>=', p), ('symbol', '<', p + 'Z')])
    return df[df.symbol.str.startswith(p)] if not df.empty else df


def strikes_of(chain, prefix):
    return sorted({int(s[len(prefix):-2]) for s in chain.symbol})


def price_at(chain, sym, ts):
    b = chain[(chain.symbol == sym) & (chain.index == ts)]
    return float(b.Open.iloc[0]) if len(b) else None


# ── One monthly contract ───────────────────────────────────────────────────────────────
def pick_strikes(cfg, chain, prefix, t_entry, F, vix_prev, days_left):
    strikes = strikes_of(chain, prefix)
    at = chain[chain.index == t_entry]
    if cfg.method == 'vix_sd':
        move = F * vix_prev / 100 * math.sqrt(days_left / 365) * cfg.sd_mult
    elif cfg.method == 'straddle':
        atm = min(strikes, key=lambda k: abs(k - F))
        ce, pe = price_at(chain, f'{prefix}{atm}CE', t_entry), price_at(chain, f'{prefix}{atm}PE', t_entry)
        if ce is None or pe is None:
            return None, None, None, 'no ATM straddle price'
        move = ce + pe
    else:
        best = {}
        for typ in ('CE', 'PE'):
            rows = at[at.symbol.str.endswith(typ) & at.Delta.notna()]
            if rows.empty:
                return None, None, None, f'no {typ} deltas'
            r = rows.iloc[(rows.Delta.abs() - cfg.delta_target).abs().argsort().iloc[0]]
            best[typ] = int(r.symbol[len(prefix):-2])
        return best['CE'], best['PE'], None, None
    calls = [k for k in strikes if k >= F + move]
    puts = [k for k in strikes if k <= F - move]
    if not calls or not puts:
        return None, None, move, f'strike beyond stored chain (have {strikes[0]}–{strikes[-1]}, need {F - move:.0f}/{F + move:.0f})'
    return min(calls), max(puts), move, None


def run_contract(exp, days, fut, vix_close, spot, cfg):
    """Returns (trade_dict | None, skip_reason | None). `exp` names the contract (its symbol date);
    it is closed on the last trading day on or before that date (a holiday-preponed expiry)."""
    cands = [d for d in days if cfg.min_dte <= (exp - d).days <= cfg.entry_cal_dte and d < exp]
    if not cands:
        return None, 'no entry day in window'
    d = cands[0]
    exit_day = max(x for x in days if x <= exp)
    if exit_day <= d:
        return None, 'no trading day between entry and expiry'
    prefix = symbol_prefix(exp)
    t_entry = pd.Timestamp(f'{d} {cfg.entry_time}')
    t_exit = pd.Timestamp(f'{exit_day} {cfg.exit_time}')

    prev = vix_close[vix_close.index < d]
    if prev.empty:
        return None, 'no India VIX close for the previous day'
    vix_prev = float(prev.iloc[-1])
    fb = fut[fut.index == t_entry - pd.Timedelta(minutes=1)]
    if fb.empty:
        return None, f'no NIFTY_F1 bar at {t_entry - pd.Timedelta(minutes=1)}'
    F = float(fb.Close.iloc[0])

    chain = load_chain(d, exp)
    if chain.empty:
        return None, 'no option data for the monthly on entry day'
    days_left = (exp - d).days
    kc, kp, move, why = pick_strikes(cfg, chain, prefix, t_entry, F, vix_prev, days_left)
    if why:
        return None, why
    lot = lot_for(d, cfg)
    qty = lot * cfg.num_lots
    sym = {'CE': f'{prefix}{kc}CE', 'PE': f'{prefix}{kp}PE'}
    entry = {t: price_at(chain, s, t_entry) for t, s in sym.items()}
    if None in entry.values() or min(entry.values()) <= 0:
        return None, 'either option has no traded price at entry'
    row = {t: chain[(chain.symbol == s) & (chain.index == t_entry)].iloc[0] for t, s in sym.items()}
    credit = sum(entry.values())

    exit_px, exit_ts, est, reason = {}, t_exit, {'CE': False, 'PE': False}, 'monthly expiry'
    if cfg.stop_mult > 0:                                     # walk every session of the hold
        for day in [x for x in days if d <= x <= exit_day]:
            ch = chain if day == d else load_chain(day, exp)
            lo = t_entry if day == d else pd.Timestamp(f'{day} 09:15')
            hi = t_exit if day == exit_day else pd.Timestamp(f'{day} 15:30')
            px = pd.DataFrame({t: ch[ch.symbol == s].Close for t, s in sym.items()}).sort_index()
            px = px[(px.index >= lo) & (px.index < hi)].ffill().dropna()
            hit = px[(px.CE + px.PE - credit) >= cfg.stop_mult * credit]
            if len(hit):
                exit_ts = hit.index[0] + pd.Timedelta(minutes=1)
                exit_px = {'CE': float(hit.CE.iloc[0]), 'PE': float(hit.PE.iloc[0])}
                reason = 'stop'
                break
    if not exit_px:
        xch = load_chain(exit_day, exp)
        listed = strikes_of(xch, prefix) if not xch.empty else []
        for t, s in sym.items():
            p = price_at(xch, s, t_exit) if not xch.empty else None
            if p is None and not xch.empty:
                prior = xch[(xch.symbol == s) & (xch.index < t_exit)]
                p = float(prior.Close.iloc[-1]) if len(prior) else None
            if p is None and listed and ((t == 'CE' and kc > listed[-1]) or (t == 'PE' and kp < listed[0])):
                p, est[t] = cfg.otm_expiry_px, True
            if p is None and not listed:                 # expiring contract absent from the archive that day
                sb = spot[spot.index == t_exit - pd.Timedelta(minutes=1)]
                if len(sb):
                    S = float(sb.Close.iloc[0])
                    p, est[t] = max(cfg.otm_expiry_px, S - kc if t == 'CE' else kp - S), True
                    reason = 'monthly expiry (intrinsic)'
            if p is None:
                return None, f'{t} {s} has no price on expiry day'
            exit_px[t] = p

    gross = sum(entry[t] - exit_px[t] for t in sym) * qty
    brk, tax, slip = trade_costs(CHARGES, d, sell=(entry['CE'] + entry['PE']) * qty,
                                 buy=(exit_px['CE'] + exit_px['PE']) * qty, orders=4, qty=qty)
    return dict(
        date=d, weekday=d.strftime('%a'), expiry=exp, dte=days_left, entry_time=t_entry, exit_time=exit_ts,
        exit_reason=reason, future=round(F, 2), vix_prev=vix_prev, move=round(move, 2) if move else None,
        ce_strike=kc, pe_strike=kp, ce_otm=round(kc - F, 1), pe_otm=round(F - kp, 1),
        lot_size=lot, qty=qty, ce_entry=entry['CE'], pe_entry=entry['PE'],
        ce_exit=exit_px['CE'], pe_exit=exit_px['PE'], ce_exit_est=est['CE'], pe_exit_est=est['PE'],
        ce_iv=float(row['CE'].IV), pe_iv=float(row['PE'].IV), ce_delta=float(row['CE'].Delta), pe_delta=float(row['PE'].Delta),
        credit=round(credit * qty, 2),
        gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2),
    ), None


def run_period(cfg, start, end):
    days = trading_days(start - datetime.timedelta(days=cfg.entry_cal_dte + 5), end + datetime.timedelta(days=5))
    exps = monthly_expiries(start, end, set(days))
    print(f'  {len(exps)} monthly expiries, {exps[0]} → {exps[-1]}; loading NIFTY_F1 / INDIAVIX …', flush=True)
    fut, vix_close, spot = load_underlyings(days[0], end)
    trades, skips = [], []
    for i, e in enumerate(exps, 1):
        try:
            t, why = run_contract(e, days, fut, vix_close, spot, cfg)
        except Exception as ex:                           # surfaced in the skip summary, never silent
            t, why = None, f'error: {type(ex).__name__}: {ex}'
        if t:
            t['source'] = 'backtest'
        (trades.append(t) if t else skips.append((e, why)))
        if i % 12 == 0:
            print(f'    … {i}/{len(exps)} expiries', flush=True)
    df = pd.DataFrame(trades).sort_values('date').reset_index(drop=True) if trades else pd.DataFrame()
    return df, skips


# ── Reporting ──────────────────────────────────────────────────────────────────────────
def max_dd(pnl):
    c = np.cumsum(pnl)
    return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0


def year_table(df, cfg):
    rows = []
    for y, g in df.groupby(pd.to_datetime(df.expiry).dt.year):
        dd, net = max_dd(g.net_pnl.values), g.net_pnl.sum()
        rows.append(dict(Year=y, Trades=len(g), WinPct=round(100 * (g.net_pnl > 0).mean(), 1),
                         GrossPnL=round(g.gross_pnl.sum()), SlippageCost=round(g.slippage.sum()),
                         **{'Brokerage/Tax': round(g.brokerage.sum() + g.taxes.sum())}, NetPnL=round(net), MaxDD=round(dd),
                         RF=round(net / -dd, 2) if dd < 0 else np.nan, Lots=cfg.num_lots, Margin=margin_for(int(y), cfg)))
    return pd.DataFrame(rows)


def report(df, skips, cfg, start, end):
    if df.empty:
        print('  no trades'); return
    print(f'\n  Year-wise by expiry year (lot size {"by date (site)" if cfg.lot_mode == "site" else cfg.lot_size} × {cfg.num_lots} lot, '
          f'method={cfg.method}, stop_mult={cfg.stop_mult}, costs: costs.py):')
    print(year_table(df, cfg).to_string(index=False))
    net, dd = df.net_pnl.sum(), max_dd(df.net_pnl.values)
    print(f'\n  Total: {len(df)} trades | GrossPnL ₹{df.gross_pnl.sum():,.0f} | SlippageCost ₹{df.slippage.sum():,.0f} | '
          f'Brokerage/Tax ₹{df.brokerage.sum() + df.taxes.sum():,.0f} | Net PnL ₹{net:,.0f} | MaxDD ₹{dd:,.0f} | '
          f'RF {net / -dd if dd < 0 else float("nan"):.2f} | win {100 * (df.net_pnl > 0).mean():.1f}% | worst trade ₹{df.net_pnl.min():,.0f}')
    est = int(df.ce_exit_est.sum() + df.pe_exit_est.sum())
    if est:
        print(f'  {est} leg exits priced at {cfg.otm_expiry_px} (strike beyond the stored expiry-day band, out of the money)')
    if skips:
        print(f'  Skipped {len(skips)} expiries:')
        for e, why in skips:
            print(f'    {e}: {why}')
    out_dir = os.path.join(os.path.dirname(__file__), 'trade_logs')
    os.makedirs(out_dir, exist_ok=True)
    fname = f"{cfg.name}_{start}_{end}{('_' + cfg.run_tag) if cfg.run_tag else ''}.csv"
    out_path = os.path.join(out_dir, fname)
    df.to_csv(out_path, index=False)
    print(f"\n  Trade log saved → {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('start', nargs='?', default='2021-10-01')
    ap.add_argument('end', nargs='?', default='2026-09-30')
    a = ap.parse_args()
    cfg = Config()
    print(f'{cfg.name}: {asdict(cfg)}')
    start, end = datetime.date.fromisoformat(a.start), datetime.date.fromisoformat(a.end)
    df, skips = run_period(cfg, start, end)
    report(df, skips, cfg, start, end)


if __name__ == '__main__':
    main()
