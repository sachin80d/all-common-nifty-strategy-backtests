"""Weekly ATR strangle — NIFTY weekly short strangle, 1.25 weekly ATRs from the money, entered
the session after the previous weekly expiry, stopped at 2.5x the credit (3x when VIX is high),
otherwise held to expiry.

Rules (defaults in strategy.json):
    Weekly ATR : Wilder ATR(ATR_WEEKS) of Mon–Fri weekly bars built from the near-month
                 future's daily bars, over COMPLETED weeks only (read before the entry week).
    Entry      : the first session after the previous weekly expiry, ENTRY_TIME, nearest weekly
                 expiry: sell the call at ATM + ATR_MULT × ATRw and the put at ATM − ATR_MULT × ATRw,
                 rounded OUTWARD to listed strikes; never closer than the FLOOR_DELTA strike of
                 its side. WING_STRIKES > 0 also buys a call/put that many strikes further out.
                 Skipped when India VIX closed above MAX_VIX the session before.
    Stop       : the strangle (shorts − wings) costs SL_MULT × the credit; SL_MULT_HIGH_VIX instead
                 when the previous VIX close is above VIX_SL_SWITCH.
    Exit       : held to expiry, closed at the session's last print.

Execution model (raw 1-minute option bars from the options lake, never resampled; a bar
labelled T covers [T, T+1min)):
    Expiry     : from the contracts actually listed in the lake (../listed_expiries.py) — the
                 static calendar is wrong in some weeks. A contract's expiry day is the last
                 trading day on or before its label on which it is listed.
    ATM        : the parity forward F = K + C − P (median over the 3 strikes nearest spot) at
                 the ENTRY_TIME bar's open, rounded to STRIKE_STEP.
    Floor      : delta from Black-76 on that forward, IV inverted from each option's own price,
                 T = calendar time to 15:30 on expiry day, r = 0. The floor strike is the first
                 strike outward whose |delta| ≤ FLOOR_DELTA.
    Entry px   : the ENTRY_TIME bar's open.
    Stop       : STOP_CHECK=close -> the strangle's value on each minute's closes; fills at those
                 closes. STOP_CHECK=high -> each leg's high (short) / low (wing), filling at
                 max(stop level, value at the bar's opens). Each session's first bar is checked
                 on its opens first, so an overnight gap fills at the opens (never at the level).
    Expiry px  : the last bar's close up to 15:30 on expiry day. A short strike beyond the
                 lake's stored strike band and out of the money is priced at OTM_EXPIRY_PX and
                 flagged *_exit_est.

Full run (entry dates, inclusive; defaults 2021-10-01 → 2026-09-30):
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
from scipy.optimize import brentq
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from nsefo_lake import options as lake_options  # noqa: E402
from nsefo_lake.bars import load_bars  # noqa: E402
from listed_expiries import listed_expiries, options_lake_for_date              # noqa: E402
from costs import strategy_charges, trade_costs               # noqa: E402
CHARGES = strategy_charges(HERE)


def symbol_prefix(exp):
    return f"NIFTY{exp.day:02d}{exp.strftime('%b').upper()}{exp.strftime('%y')}"


# ── Config ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Config:
    name: str = 'weekly_atr_short_strangle'
    entry_time: str = os.environ.get('ENTRY_TIME', '11:15')
    atr_weeks: int = int(os.environ.get('ATR_WEEKS', 5))
    atr_mult: float = float(os.environ.get('ATR_MULT', 1.25))
    floor_delta: float = float(os.environ.get('FLOOR_DELTA', 0.05))
    sl_mult: float = float(os.environ.get('SL_MULT', 2.5))
    sl_mult_high_vix: float = float(os.environ.get('SL_MULT_HIGH_VIX', 3.0))
    vix_sl_switch: float = float(os.environ.get('VIX_SL_SWITCH', 18))
    max_vix: float = float(os.environ.get('MAX_VIX', 30))
    wing_strikes: int = int(os.environ.get('WING_STRIKES', 0))
    stop_check: str = os.environ.get('STOP_CHECK', 'high')             # 'high' (conservative) | 'close'
    num_lots: int = int(os.environ.get('NUM_LOTS', 1))                 # 1 lot; the page scales to other lot counts
    lot_size: int = int(os.environ.get('LOT_SIZE', 65))                # NIFTY lot size
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')                # 'fixed' | 'site'
    otm_expiry_px: float = float(os.environ.get('OTM_EXPIRY_PX', 0.05))
    strike_step: int = 50
    margin_per_lot_pre2025: int = 75_000          # approximate naked-straddle margin per lot
    margin_per_lot_2025: int = 120_000
    margin_per_lot_wings: int = 65_000            # hedged (iron condor) margin per lot, used when WING_STRIKES > 0
    run_tag: str = os.environ.get('RUN_TAG', '')

    @property
    def legs(self):
        return 4 if self.wing_strikes > 0 else 2


def lot_for(d, cfg):
    if cfg.lot_mode == 'site':
        return 75 if d < datetime.date(2025, 12, 31) else 65
    return cfg.lot_size


def margin_for(year, cfg):
    if cfg.wing_strikes > 0:
        return cfg.margin_per_lot_wings * cfg.num_lots
    return (cfg.margin_per_lot_2025 if year >= 2025 else cfg.margin_per_lot_pre2025) * cfg.num_lots


# ── Market data ────────────────────────────────────────────────────────────────────────
def load_daily(start, end):
    out = {}
    for s in ('NIFTY_F1', 'INDIAVIX', 'NIFTY'):
        m = load_bars(s, start - datetime.timedelta(days=8), end, session_only=True)
        df = m.groupby(m.index.normalize()).agg(Open=('Open', 'first'), High=('High', 'max'), Low=('Low', 'min'),
                                                Close=('Close', 'last'), Volume=('Volume', 'sum'))
        df.index.name = 'Date'
        out[s] = df
    return out


def weekly_atr(fut_daily, n):
    w = fut_daily.resample('W-FRI').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}).dropna()
    pc = w.Close.shift(1)
    tr = pd.concat([w.High - w.Low, (w.High - pc).abs(), (w.Low - pc).abs()], axis=1).max(axis=1).dropna()
    return tr.ewm(alpha=1 / n, adjust=False).mean()          # Wilder smoothing; index = week-ending Friday


def load_chain(d, exp, symbols=None):
    if symbols:
        raw, _ = lake_options.load_day(d, symbols)
        return raw
    p = symbol_prefix(exp)
    _, df = lake_options.load_day(d, user_filters=[('symbol', '>=', p), ('symbol', '<', p + 'Z')])
    return df[df.symbol.str.startswith(p)] if not df.empty else df


# ── Black-76 delta (floor) ─────────────────────────────────────────────────────────────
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


# ── Weekly schedule from the listed contracts ──────────────────────────────────────────
def weekly_schedule(lx, start, end):
    """[(entry_day, contract_label, expiry_day)], one per week, entry = first session after the
    previous actual expiry. A label's expiry day = last listed day on or before it."""
    days = sorted(lx)
    last_listed = {}
    for d in days:
        for lab in lx[d]:
            if d <= lab:
                last_listed[lab] = d
    expiry_days = sorted({v for v in last_listed.values()})
    out = []
    for prev in expiry_days:
        nxt = [d for d in days if d > prev]
        if not nxt:
            break
        d = nxt[0]
        if not start <= d <= end:
            continue
        labs = [lab for lab in lx[d] if lab >= d]
        if not labs:
            continue
        lab = labs[0]
        out.append((d, lab, last_listed[lab]))
    return out


# ── One week ───────────────────────────────────────────────────────────────────────────
def run_week(d, lab, xday, daily, atr, lx, cfg):
    prefix = symbol_prefix(lab)
    t_entry = pd.Timestamp(f'{d} {cfg.entry_time}')
    vix = daily['INDIAVIX'].Close
    prev = vix[vix.index.date < d]
    if prev.empty:
        return None, 'no India VIX close for the previous day'
    vix_prev = float(prev.iloc[-1])
    if vix_prev > cfg.max_vix:
        return None, f'skipped: previous VIX close {vix_prev:.2f} > MAX_VIX {cfg.max_vix}'
    week_start = pd.Timestamp(d) - pd.Timedelta(days=pd.Timestamp(d).weekday())
    a = atr[atr.index < week_start]
    if a.empty:
        return None, 'no completed weeks for ATR'
    atrw = float(a.iloc[-1])

    chain = load_chain(d, lab)
    if chain.empty:
        return None, 'no option data for the weekly on entry day'
    at = chain[chain.index == t_entry]
    if at.empty:
        return None, f'no option bars at {cfg.entry_time}'
    spot = float(at.underlying_price.iloc[0])
    px = dict(zip(at.symbol, at.Open))
    ks = sorted({int(s[len(prefix):-2]) for s in at.symbol})
    near = sorted(ks, key=lambda k: abs(k - spot))[:3]
    fwds = [k + px[f'{prefix}{k}CE'] - px[f'{prefix}{k}PE'] for k in near if f'{prefix}{k}CE' in px and f'{prefix}{k}PE' in px]
    if not fwds:
        return None, 'no CE/PE pair near spot'
    F = float(np.median(fwds))
    atm = int(round(F / cfg.strike_step) * cfg.strike_step)
    cs = [k for k in ks if k >= atm + cfg.atr_mult * atrw]
    ps = [k for k in ks if k <= atm - cfg.atr_mult * atrw]
    if not cs or not ps:
        return None, f'strike beyond stored chain (have {ks[0]}–{ks[-1]}, need {atm - cfg.atr_mult * atrw:.0f}/{atm + cfg.atr_mult * atrw:.0f})'
    kc, kp = min(cs), max(ps)
    T = (pd.Timestamp(f'{xday} 15:30') - t_entry).total_seconds() / 86400 / 365
    floor_used = {'CE': False, 'PE': False}
    if cfg.floor_delta > 0:
        for typ in ('CE', 'PE'):
            side = [k for k in ks if f'{prefix}{k}{typ}' in px and (k > F if typ == 'CE' else k < F)]
            ok = [k for k in side if abs(b76_delta(F, k, T, px[f'{prefix}{k}{typ}'], typ)) <= cfg.floor_delta]
            if not ok:
                continue
            fk = min(ok) if typ == 'CE' else max(ok)
            if typ == 'CE' and kc < fk:
                kc, floor_used['CE'] = fk, True
            if typ == 'PE' and kp > fk:
                kp, floor_used['PE'] = fk, True

    legs = {'CE': (f'{prefix}{kc}CE', -1), 'PE': (f'{prefix}{kp}PE', -1)}           # -1 = short
    if cfg.wing_strikes > 0:
        legs['WCE'] = (f'{prefix}{kc + cfg.wing_strikes * cfg.strike_step}CE', +1)
        legs['WPE'] = (f'{prefix}{kp - cfg.wing_strikes * cfg.strike_step}PE', +1)
    entry = {k: px.get(s) for k, (s, _) in legs.items()}
    if any(v is None or v <= 0 for v in entry.values()):
        return None, 'an option has no traded price at entry'
    credit = sum(-sgn * entry[k] for k, (_, sgn) in legs.items())               # shorts − wings
    if credit <= 0:
        return None, 'non-positive credit'
    mult = cfg.sl_mult_high_vix if vix_prev > cfg.vix_sl_switch else cfg.sl_mult
    level = mult * credit
    reason_stop = f'stop {mult:g}x credit'

    # walk every session of the hold
    sessions = [x for x in sorted(lx) if d <= x <= xday]
    exit_px, exit_ts, reason, worst = None, None, 'expiry', 0.0
    for day in sessions:
        raw = load_chain(day, lab, [s for s, _ in legs.values()])
        if any(s not in raw for s, _ in legs.values()):
            if day == xday:
                break                                  # expiry-day gaps handled below
            continue                                   # a leg has no data this session; carry on
        lo = t_entry if day == d else pd.Timestamp(f'{day} 09:15')
        bars = {k: raw[s][(raw[s].index >= lo) & (raw[s].index <= pd.Timestamp(f'{day} 15:30'))][['Open', 'High', 'Low', 'Close']]
                for k, (s, _) in legs.items()}
        bars = {k: b.where(b > 0) for k, b in bars.items()}            # zero prints are bad data, not a free buy-back
        idx = sorted(set().union(*[b.index for b in bars.values()]))
        cols = {k: b.reindex(idx).ffill() for k, b in bars.items()}
        if any(c.Close.isna().all() for c in cols.values()):
            continue
        for k in cols:
            cols[k] = cols[k].fillna({c: entry[k] for c in ('Open', 'High', 'Low', 'Close')})
        val = lambda field_s, field_w, i: sum((cols[k][field_s].iloc[i] if sgn < 0 else cols[k][field_w].iloc[i]) * -sgn for k, (_, sgn) in legs.items())
        for i, ts in enumerate(idx):
            if i == 0:
                v_open = val('Open', 'Open', i)
                if v_open >= level:                    # gapped through overnight / at the open
                    exit_px = {k: float(cols[k].Open.iloc[i]) for k in legs}; exit_ts, reason = ts, reason_stop
                    break
            v = val('Close', 'Close', i) if cfg.stop_check == 'close' else val('High', 'Low', i)
            worst = max(worst, val('High', 'Low', i))
            if v >= level:
                if cfg.stop_check == 'close':
                    exit_px = {k: float(cols[k].Close.iloc[i]) for k in legs}
                else:
                    # fill the position at max(stop level, its value at the opens); every leg at its
                    # close except the largest short, which takes the remainder clipped to its bar
                    target = max(level, val('Open', 'Open', i))
                    exit_px = {k: float(cols[k].Close.iloc[i]) for k in legs}
                    big = max((k for k in legs if legs[k][1] < 0), key=lambda k: exit_px[k])
                    rest = sum(exit_px[k] * -legs[k][1] for k in legs if k != big)
                    exit_px[big] = float(np.clip(target - rest, cols[big].Low.iloc[i], cols[big].High.iloc[i]))
                exit_ts, reason = ts, reason_stop
                break
        if exit_px:
            break

    est = {k: False for k in legs}
    if not exit_px:
        raw = load_chain(xday, lab, [s for s, _ in legs.values()])
        listed = load_chain(xday, lab)
        lk = sorted({int(s[len(prefix):-2]) for s in listed.symbol}) if not listed.empty else []
        exit_px = {}
        for k, (s, sgn) in legs.items():
            b = raw.get(s)
            b = b[(b.index <= pd.Timestamp(f'{xday} 15:30')) & (b.Close > 0)] if b is not None else None
            if b is not None and len(b):
                exit_px[k] = float(b.Close.iloc[-1])
            else:
                strike = int(s[len(prefix):-2]); typ = s[-2:]
                if lk and ((typ == 'CE' and strike > lk[-1]) or (typ == 'PE' and strike < lk[0])):
                    exit_px[k], est[k] = cfg.otm_expiry_px, True
                else:
                    return None, f'{k} {s} has no price on expiry day {xday}'
        exit_ts = pd.Timestamp(f'{xday} 15:30')

    lot = lot_for(d, cfg); qty = lot * cfg.num_lots
    gross = sum((entry[k] - exit_px[k]) * (-sgn) for k, (_, sgn) in legs.items()) * qty
    # shorts (sgn < 0) sell at entry and buy at exit; wings the other way round
    sell = sum(entry[k] if sgn < 0 else exit_px[k] for k, (_, sgn) in legs.items()) * qty
    buy = sum(exit_px[k] if sgn < 0 else entry[k] for k, (_, sgn) in legs.items()) * qty
    brk, tax, slip = trade_costs(CHARGES, d, sell=sell, buy=buy, orders=2 * cfg.legs, qty=qty)
    return dict(
        date=d, weekday=d.strftime('%a'), expiry=xday, contract=prefix, sessions=len([x for x in sessions if x <= exit_ts.date()]),
        entry_time=t_entry, exit_time=exit_ts, exit_reason=reason,
        vix_prev=vix_prev, atr_week=round(atrw, 1), forward=round(F, 1), atm=atm, sl_mult=mult,
        ce_strike=kc, pe_strike=kp, ce_floor=floor_used['CE'], pe_floor=floor_used['PE'],
        ce_otm=round(kc - F, 1), pe_otm=round(F - kp, 1), lot_size=lot, qty=qty,
        ce_entry=entry['CE'], pe_entry=entry['PE'], ce_exit=round(exit_px['CE'], 2), pe_exit=round(exit_px['PE'], 2),
        ce_exit_est=est['CE'], pe_exit_est=est['PE'],
        ce_delta=round(b76_delta(F, kc, T, entry['CE'], 'CE'), 4), pe_delta=round(b76_delta(F, kp, T, entry['PE'], 'PE'), 4),
        credit=round(credit * qty, 2), stop_level=round(level * qty, 2), mae=round(-(worst - credit) * qty, 2),
        gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2),
        source='backtest',
    ), None


def run_period(cfg, start, end):
    lx = listed_expiries()
    sched = weekly_schedule(lx, start, end)
    print(f'  {len(sched)} weeks, {sched[0][0]} → {sched[-1][0]}; loading NIFTY_F1 / INDIAVIX daily …', flush=True)
    daily = load_daily(start - datetime.timedelta(days=400), end + datetime.timedelta(days=10))
    atr = weekly_atr(daily['NIFTY_F1'], cfg.atr_weeks)
    trades, skips = [], []
    for i, (d, lab, xday) in enumerate(sched, 1):
        try:
            t, why = run_week(d, lab, xday, daily, atr, lx, cfg)
        except Exception as ex:                        # surfaced in the skip summary, never silent
            t, why = None, f'error: {type(ex).__name__}: {ex}'
        (trades.append(t) if t else skips.append((d, why)))
        if i % 25 == 0:
            print(f'    … {i}/{len(sched)} weeks', flush=True)
    df = pd.DataFrame(trades).sort_values('date').reset_index(drop=True) if trades else pd.DataFrame()
    return df, skips


# ── Reporting ──────────────────────────────────────────────────────────────────────────
def max_dd(pnl):
    c = np.cumsum(pnl)
    return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0


def report(df, skips, cfg, start, end):
    if df.empty:
        print('  no trades'); return
    rows = []
    for y, g in df.groupby(pd.to_datetime(df.date).dt.year):
        dd, net = max_dd(g.net_pnl.values), g.net_pnl.sum()
        rows.append(dict(Year=y, Trades=len(g), WinPct=round(100 * (g.net_pnl > 0).mean(), 1),
                         GrossPnL=round(g.gross_pnl.sum()), SlippageCost=round(g.slippage.sum()),
                         **{'Brokerage/Tax': round(g.brokerage.sum() + g.taxes.sum())}, NetPnL=round(net), MaxDD=round(dd),
                         RF=round(net / -dd, 2) if dd < 0 else np.nan, Lots=cfg.num_lots, Margin=margin_for(int(y), cfg)))
    print(f'\n  Year-wise (lot size {"by date (site)" if cfg.lot_mode == "site" else cfg.lot_size} × {cfg.num_lots} lot, stop_check={cfg.stop_check}, '
          f'wings={cfg.wing_strikes}, costs: costs.py):')
    print(pd.DataFrame(rows).to_string(index=False))
    net, dd = df.net_pnl.sum(), max_dd(df.net_pnl.values)
    print(f'\n  Total: {len(df)} trades | GrossPnL ₹{df.gross_pnl.sum():,.0f} | SlippageCost ₹{df.slippage.sum():,.0f} | '
          f'Brokerage/Tax ₹{df.brokerage.sum() + df.taxes.sum():,.0f} | Net PnL ₹{net:,.0f} | MaxDD ₹{dd:,.0f} | '
          f'RF {net / -dd if dd < 0 else float("nan"):.2f} | win {100 * (df.net_pnl > 0).mean():.1f}% | worst trade ₹{df.net_pnl.min():,.0f}')
    print(f'  Exit mix: {df.exit_reason.value_counts().to_dict()}')
    est = int(df.ce_exit_est.sum() + df.pe_exit_est.sum())
    if est:
        print(f'  {est} leg exits priced at {cfg.otm_expiry_px} (strike beyond the stored expiry-day band, out of the money)')
    if skips:
        why = pd.Series([w.split(' (')[0] for _, w in skips]).value_counts()
        print(f'  Not traded {len(skips)} weeks: ' + '; '.join(f'{k} ×{v}' for k, v in why.items()))
    out_dir = os.path.join(HERE, 'trade_logs')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{cfg.name}_{start}_{end}{('_' + cfg.run_tag) if cfg.run_tag else ''}.csv")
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
