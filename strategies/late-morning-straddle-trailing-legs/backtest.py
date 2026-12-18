"""Straddle with trailing leg stops — NIFTY intraday short ATM straddle.

Rules (defaults in strategy.json):
    Entry : at ENTRY_TIME sell the ATM CE and ATM PE of the nearest weekly expiry.
    Stop  : each leg starts with a stop LEG_SL_PCT % above its own entry price.
    Trail : per leg, for every full TRAIL_X the leg's lowest price so far is below its
            entry, the stop is lowered by TRAIL_Y from the initial stop (whole steps only).
            TRAIL_UNIT 'points' = option points, 'pct' = % of the entry price.
            ARM_PROFIT_PCT > 0 starts trailing only once the leg is that % in profit.
    Exit  : a stopped leg is closed alone; whatever is still open closes at EXIT_TIME.
            One straddle a day, no re-entry.

Execution model (1-minute raw option bars from the options lake — never resampled; a bar
labelled T covers [T, T+1min)):
    ATM     : parity forward F = K + C - P, median over the 3 strikes nearest spot, priced at
              the close of the bar ending at ENTRY_TIME (i.e. known at ENTRY_TIME); strike =
              F rounded to STRIKE_STEP. Matches the source's "expiry's own future if listed,
              else the parity forward" basis.
    Entry   : that same bar's close (the last traded price at ENTRY_TIME).
    Stops   : checked on every bar from ENTRY_TIME up to EXIT_TIME. A bar's high at or above
              the current stop exits the leg. Then the trail is lowered using the bar's low,
              and (SAME_BAR=conservative) that same bar's high is re-checked against the
              lowered stop, since a 1-min bar can't say whether the low or the high came first.
    Fill    : FILL=realistic -> max(stop, bar open) for the gap-through case (short buy-back);
              FILL=site      -> exactly at the stop level, as the source backtest does.
    Time    : the open of the EXIT_TIME bar.

Full run (dates inclusive; defaults 2021-10-01 → 2026-09-30):
    python backtest.py 2021-10-01 2026-09-30
"""
import argparse
import datetime
import glob
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from nsefo_lake import options as lake_options  # noqa: E402
from nsefo_lake.expiries import option_expiries  # noqa: E402
from nsefo_lake.options import option_days  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from costs import strategy_charges, trade_costs   # noqa: E402
from greeks import b76_delta, years_to            # noqa: E402
from listed_expiries import listed_expiries       # noqa: E402
CHARGES = strategy_charges(HERE)


def use_strategy(strategy_dir):
    """Run this engine for another strategy folder: its strategy.json costs and trade_logs/."""
    global HERE, CHARGES
    HERE, CHARGES = strategy_dir, strategy_charges(strategy_dir)

# ── Data lake ────────────────────────────────────────────────────────────────────────
def trading_days(start, end):
    return [d for d in option_days('NIFTY') if start <= d <= end]


_EXPIRIES = option_expiries('NIFTY')


def nearest_expiry(d):
    return next(e for e in _EXPIRIES if e >= d)


_LX = None


def expiry_day_label(d):
    """The listed weekly whose last session is d (a holiday-preponed contract keeps its label), else None."""
    global _LX
    _LX = _LX or listed_expiries()
    labs = _LX.get(d) or []
    if not labs:
        return None
    lab = labs[0]
    last = max(x for x, v in _LX.items() if lab in v and x <= lab)
    return lab if last == d else None


def symbol_prefix(exp):
    return f"NIFTY{exp.day:02d}{exp.strftime('%b').upper()}{exp.strftime('%y')}"


# ── Config ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Config:
    name: str = 'straddle_per_leg_trailing_sl'
    entry_time: str = os.environ.get('ENTRY_TIME', '11:00')
    exit_time: str = os.environ.get('EXIT_TIME', '14:30')
    leg_sl_pct: float = float(os.environ.get('LEG_SL_PCT', 30))
    trail_x: float = float(os.environ.get('TRAIL_X', 5))
    trail_y: float = float(os.environ.get('TRAIL_Y', 5))
    trail_unit: str = os.environ.get('TRAIL_UNIT', 'points')
    arm_profit_pct: float = float(os.environ.get('ARM_PROFIT_PCT', 0))
    num_lots: int = int(os.environ.get('NUM_LOTS', 1))                  # 1 lot; the page scales to other lot counts
    lot_size: int = int(os.environ.get('LOT_SIZE', 65))                 # NIFTY lot size
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')                 # 'fixed' | 'site' (75 before 2025-12-31, then 65)
    fill: str = os.environ.get('FILL', 'realistic')                     # 'realistic' | 'site'
    same_bar: str = os.environ.get('SAME_BAR', 'conservative')          # 'conservative' | 'optimistic'
    offset_points: int = int(os.environ.get('OFFSET_POINTS', 0))          # CE at ATM + offset, PE at ATM - offset
    target_premium: float = float(os.environ.get('TARGET_PREMIUM', 0))   # > 0: pick each leg by premium instead of ATM
    selection: str = os.environ.get('SELECTION', 'lowest_ge')           # 'lowest_ge' | 'closest' | 'highest_le'
    min_premium: float = float(os.environ.get('MIN_PREMIUM', 0))        # premium rule: options priced below this are not candidates
    expiry_day_only: bool = os.environ.get('EXPIRY_DAY_ONLY', '0') == '1'  # trade only the weekly's last session (dte 0)
    target_delta: float = float(os.environ.get('TARGET_DELTA', 0))      # > 0: CE / PE with |delta| closest to this
    mtm_sl: float = float(os.environ.get('MTM_SL', 0))                  # > 0: close everything at -₹ this (whole position)
    mtm_target: float = float(os.environ.get('MTM_TARGET', 0))          # > 0: close everything at +₹ this
    reentry_at: str = os.environ.get('REENTRY_AT', '')                  # 'HH:MM': one fresh straddle then if both legs stopped by it
    move_other_to_cost: bool = os.environ.get('MOVE_OTHER_TO_COST', '0') == '1'  # survivor's stop to its entry once a leg stops
    atm_basis: str = os.environ.get('ATM_BASIS', 'forward')             # 'forward' (parity, 3 strikes) | 'spot'
    entry_px: str = os.environ.get('ENTRY_PX', 'prev_close')            # 'prev_close' (bar ending at ENTRY_TIME) | 'open' (ENTRY_TIME bar's open)
    strike_step: int = 50
    margin_per_lot_pre2025: int = 75_000                                # approximate naked-straddle margin per lot
    margin_per_lot_2025: int = 120_000
    workers: int = int(os.environ.get('WORKERS', 6))
    run_tag: str = os.environ.get('RUN_TAG', '')


def lot_for(d, cfg):
    if cfg.lot_mode == 'site':
        return 75 if d < datetime.date(2025, 12, 31) else 65
    return cfg.lot_size


def margin_for(year, cfg):
    return (cfg.margin_per_lot_2025 if year >= 2025 else cfg.margin_per_lot_pre2025) * cfg.num_lots


# ── Leg simulation ─────────────────────────────────────────────────────────────────────
def simulate_leg(bars, entry, start_ts, exit_ts, cfg):
    """Short one option leg. bars: that contract's 1-min OHLC. Returns (exit_px, exit_ts, reason)."""
    s0 = entry * (1 + cfg.leg_sl_pct / 100)
    x, y = (cfg.trail_x, cfg.trail_y) if cfg.trail_unit == 'points' else (entry * cfg.trail_x / 100, entry * cfg.trail_y / 100)
    arm_px = entry * (1 - cfg.arm_profit_pct / 100)
    stop, low = s0, entry

    def fill(level, bar_open):
        return max(level, bar_open) if cfg.fill == 'realistic' else level

    win = bars[(bars.index >= start_ts) & (bars.index < exit_ts)]
    for ts, o, h, lo in zip(win.index, win.Open.values, win.High.values, win.Low.values):
        if h >= stop:
            return fill(stop, o), ts, 'leg trail stop' if stop < s0 else 'leg stop'
        low = min(low, lo)
        if cfg.arm_profit_pct <= 0 or low <= arm_px:
            new_stop = min(stop, s0 - math.floor((entry - low) / x + 1e-9) * y)
            if new_stop < stop:
                stop = new_stop
                if cfg.same_bar == 'conservative' and h >= stop:
                    return stop, ts, 'leg trail stop'
    return None, exit_ts, 'time'


def simulate_cost_stop(bars, entry, start_ts, exit_ts, cfg):
    """Survivor leg after the other leg stopped: a stop at its own entry price from start_ts."""
    win = bars[(bars.index >= start_ts) & (bars.index < exit_ts)]
    hit = win[win.High >= entry]
    if hit.empty:
        return None
    ts = hit.index[0]
    return (max(entry, float(hit.Open.iloc[0])) if cfg.fill == 'realistic' else entry), ts, 'leg stop at cost'


def apply_mtm(legs, t_entry, t_exit, qty, cfg):
    """Whole-position MTM stop / target over the leg-stop results. Each minute the stop is
    checked on the worst case (open shorts at their bar highs) and the target on the best case
    (at their lows); a bar touching both is a stop. The bar's opens are checked first, and a
    gap through the level fills at the opens; otherwise the open legs close at the bar's
    close, with the largest leg taking whatever makes the position exactly the level (clipped
    to that leg's own bar range). Returns 'stop' / 'target' / None and updates legs."""
    idx = pd.date_range(t_entry, t_exit - pd.Timedelta(minutes=1), freq='1min')
    cols = {t: L['bars'][['Open', 'High', 'Low', 'Close']].reindex(idx).ffill().fillna(L['entry']) for t, L in legs.items()}
    for i, ts in enumerate(idx):
        live = [t for t, L in legs.items() if ts < L['exit_ts'] or L['reason'] == 'time']
        if not live:
            return None
        real = sum((L['entry'] - L['exit']) * qty for t, L in legs.items() if t not in live)
        def mtm(field):
            return real + sum((legs[t]['entry'] - cols[t][field].iloc[i]) * qty for t in live)
        for field, kind in (('Open', 'gap'), ('High', 'stop'), ('Low', 'target')):
            v = mtm(field)
            hit = ('stop' if cfg.mtm_sl > 0 and v <= -cfg.mtm_sl else
                   'target' if cfg.mtm_target > 0 and v >= cfg.mtm_target and field != 'High' else None)
            if kind == 'stop' and hit != 'stop':
                continue
            if kind == 'target' and hit != 'target':
                continue
            if hit is None:
                continue
            if kind == 'gap':
                px = {t: float(cols[t].Open.iloc[i]) for t in live}
            else:
                level = -cfg.mtm_sl if hit == 'stop' else cfg.mtm_target
                px = {t: float(cols[t].Close.iloc[i]) for t in live}
                big = max(live, key=lambda t: px[t])
                rest = real + sum((legs[t]['entry'] - px[t]) * qty for t in live if t != big)
                want = legs[big]['entry'] - (level - rest) / qty
                px[big] = float(np.clip(want, cols[big].Low.iloc[i], cols[big].High.iloc[i]))
            for t in live:
                legs[t]['exit'], legs[t]['exit_ts'], legs[t]['reason'] = px[t], ts, hit
            return hit
    return None


def run_day(d, cfg):
    """Returns (trade_dict | None, skip_reason | None)."""
    exp = expiry_day_label(d) if cfg.expiry_day_only else nearest_expiry(d)
    if exp is None:
        return None, 'not an expiry day'
    prefix = symbol_prefix(exp)
    _, chain = lake_options.load_day(d, user_filters=[('symbol', '>=', prefix), ('symbol', '<', prefix + 'Z')])
    if chain.empty:
        return None, 'no option data for expiry'
    chain = chain[chain.symbol.str.startswith(prefix)]

    t_entry = pd.Timestamp(f'{d} {cfg.entry_time}')
    t_exit = pd.Timestamp(f'{d} {cfg.exit_time}')
    t_ref = t_entry - pd.Timedelta(minutes=1) if cfg.entry_px == 'prev_close' else t_entry
    col = 'Close' if cfg.entry_px == 'prev_close' else 'Open'   # either way, the price known at ENTRY_TIME
    at = chain[chain.index == t_ref]
    if at.empty:
        return None, f'no bars at {t_ref.time()}'
    spot = float(at.underlying_price.iloc[0])
    px = {s: c for s, c in zip(at.symbol, at[col])}
    strikes = sorted({int(s[len(prefix):-2]) for s in at.symbol})
    near = sorted(strikes, key=lambda k: abs(k - spot))[:3]
    fwds = [k + px[f'{prefix}{k}CE'] - px[f'{prefix}{k}PE'] for k in near if f'{prefix}{k}CE' in px and f'{prefix}{k}PE' in px]
    if not fwds:
        return None, 'no CE/PE pair near spot'
    fwd = float(np.median(fwds))
    k = int(round((fwd if cfg.atm_basis == 'forward' else spot) / cfg.strike_step) * cfg.strike_step)
    strike = {'CE': k + cfg.offset_points, 'PE': k - cfg.offset_points}
    if cfg.target_delta > 0:                       # Black-76 on the forward (archive greeks are missing in some eras)
        T = years_to(t_entry, exp)
        for typ in ('CE', 'PE'):
            c = [(int(sy[len(prefix):-2]), p) for sy, p in zip(at.symbol, at[col]) if sy.endswith(typ) and p > 0]
            c = [(kk, abs(b76_delta(fwd, kk, T, p, typ))) for kk, p in c if (kk > fwd if typ == 'CE' else kk < fwd)]
            c = [x for x in c if np.isfinite(x[1])]
            if not c:
                return None, f'no OTM {typ} deltas at {cfg.entry_time}'
            if not any(x[1] <= cfg.target_delta for x in c):
                return None, f'every stored OTM {typ} has |delta| above {cfg.target_delta} (strike band too narrow)'
            strike[typ] = min(c, key=lambda x: abs(x[1] - cfg.target_delta))[0]
    if cfg.target_premium > 0:
        traded = at[at.Volume > 0] if 'Volume' in at else at
        for typ in ('CE', 'PE'):
            c = [(int(sy[len(prefix):-2]), p) for sy, p in zip(traded.symbol, traded[col]) if sy.endswith(typ) and p > 0]
            c = [(kk, p) for kk, p in c if (kk > fwd if typ == 'CE' else kk < fwd) and p >= cfg.min_premium]   # OTM only
            if not any(p >= cfg.target_premium for _, p in c):
                return None, f'no OTM {typ} worth the target premium (rule skip)'
            if not any(p < cfg.target_premium for _, p in c):
                return None, f'every stored OTM {typ} is above the target premium (strike band too narrow)'
            if cfg.selection == 'lowest_ge':
                c = [x for x in c if x[1] >= cfg.target_premium]; pick = min(c, key=lambda x: x[1]) if c else None
            elif cfg.selection == 'highest_le':
                c = [x for x in c if x[1] <= cfg.target_premium]; pick = max(c, key=lambda x: x[1]) if c else None
            else:
                pick = min(c, key=lambda x: abs(x[1] - cfg.target_premium)) if c else None
            if pick is None:
                return None, f'no OTM {typ} for the premium rule at {cfg.entry_time}'
            strike[typ] = pick[0]

    lot = lot_for(d, cfg)
    qty = lot * cfg.num_lots
    legs = {}
    for typ in ('CE', 'PE'):
        sym = f'{prefix}{strike[typ]}{typ}'
        bars = chain[chain.symbol == sym].sort_index()
        e = bars.loc[bars.index == t_ref, col]
        if e.empty or float(e.iloc[0]) <= 0:
            return None, f'{typ} has no traded price at {cfg.entry_time}'
        e = float(e.iloc[0])
        xp, xts, why = simulate_leg(bars, e, t_entry, t_exit, cfg)
        if xp is None:
            xb = bars.loc[bars.index == t_exit, 'Open']
            if xb.empty:
                prior = bars[bars.index < t_exit]
                if prior.empty:
                    return None, f'{typ} has no price at {cfg.exit_time}'
                xp, xts = float(prior.Close.iloc[-1]), prior.index[-1]
            else:
                xp = float(xb.iloc[0])
        row = bars.loc[bars.index == t_ref].iloc[0]
        legs[typ] = dict(sym=sym, entry=e, exit=float(xp), exit_ts=pd.Timestamp(xts), reason=why, bars=bars,
                         iv=float(row.IV) if 'IV' in row else np.nan, delta=float(row.Delta) if 'Delta' in row else np.nan)

    if cfg.move_other_to_cost:
        stopped = [t for t, L in legs.items() if L['reason'] != 'time']
        if len(stopped) >= 1:
            first = min(stopped, key=lambda t: legs[t]['exit_ts'])
            other = 'PE' if first == 'CE' else 'CE'
            L = legs[other]
            hit = simulate_cost_stop(L['bars'], L['entry'], legs[first]['exit_ts'] + pd.Timedelta(minutes=1), L['exit_ts'] if L['reason'] != 'time' else t_exit, cfg)
            if hit:
                L['exit'], L['exit_ts'], L['reason'] = hit[0], pd.Timestamp(hit[1]), hit[2]

    mtm_hit = apply_mtm(legs, t_entry, t_exit, qty, cfg) if (cfg.mtm_sl > 0 or cfg.mtm_target > 0) else None

    # Straddle MTM path (closes while a leg is open, its exit price after) for MAE/MFE.
    idx = pd.date_range(t_entry, t_exit - pd.Timedelta(minutes=1), freq='1min')
    val = np.zeros(len(idx))
    for L in legs.values():
        c = L['bars'].Close.reindex(idx).ffill().fillna(L['entry']).values
        val += np.where(idx < L['exit_ts'], c, L['exit'])
    mtm = (legs['CE']['entry'] + legs['PE']['entry'] - val) * qty

    reasons = [L['reason'] for L in legs.values()]
    gross = sum(L['entry'] - L['exit'] for L in legs.values()) * qty
    brk, tax, slip = trade_costs(CHARGES, d, sell=(legs['CE']['entry'] + legs['PE']['entry']) * qty,
                                 buy=(legs['CE']['exit'] + legs['PE']['exit']) * qty, orders=4, qty=qty)
    return dict(
        date=d, weekday=d.strftime('%a'), expiry=exp, dte=(exp - d).days, spot=round(spot, 2), forward=round(fwd, 2),
        strike=k, ce_strike=strike['CE'], pe_strike=strike['PE'], lot_size=lot, qty=qty,
        ce_entry=legs['CE']['entry'], pe_entry=legs['PE']['entry'],
        ce_exit=round(legs['CE']['exit'], 2), pe_exit=round(legs['PE']['exit'], 2),
        ce_exit_time=legs['CE']['exit_ts'].strftime('%H:%M'), pe_exit_time=legs['PE']['exit_ts'].strftime('%H:%M'),
        ce_reason=legs['CE']['reason'], pe_reason=legs['PE']['reason'],
        entry_time=t_entry, exit_time=max(L['exit_ts'] for L in legs.values()) if 'time' not in reasons else t_exit,
        exit_reason=mtm_hit or ('time' if 'time' in reasons else next((r for r in ('leg stop at cost', 'leg trail stop') if r in reasons), 'leg stop')),
        premium=round((legs['CE']['entry'] + legs['PE']['entry']) * qty, 2),
        ce_iv=legs['CE']['iv'], pe_iv=legs['PE']['iv'], ce_delta=legs['CE']['delta'], pe_delta=legs['PE']['delta'],
        mae=round(float(mtm.min()), 2), mfe=round(float(mtm.max()), 2),
        gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax, net_pnl=round(gross - slip - brk - tax, 2),
    ), None


def _run_day_safe(args):
    d, cfg = args
    try:
        t, why = run_day(d, cfg)
        out = [t] if t else []
        if t and cfg.reentry_at and t['ce_reason'] != 'time' and t['pe_reason'] != 'time' \
                and t['exit_time'] < pd.Timestamp(f'{d} {cfg.reentry_at}'):
            t2, why2 = run_day(d, Config(**{**asdict(cfg), 'entry_time': cfg.reentry_at, 'reentry_at': ''}))
            if t2:
                out.append(t2)
        return d, out or None, why
    except Exception as e:                                 # surfaced in the skip summary, never silent
        return d, None, f'error: {type(e).__name__}: {e}'


def run_period(cfg, start, end):
    days = trading_days(start, end)
    if cfg.expiry_day_only:
        days = [d for d in days if expiry_day_label(d)]
    print(f'  {len(days)} trading days with NIFTY option data, {start} → {end}  (workers={cfg.workers})')
    trades, skips = [], []
    with ProcessPoolExecutor(max_workers=cfg.workers) as ex:
        for i, (d, t, why) in enumerate(ex.map(_run_day_safe, [(d, cfg) for d in days], chunksize=4), 1):
            (trades.extend(t) if t else skips.append((d, why)))
            if i % 100 == 0:
                print(f'    … {i}/{len(days)} days', flush=True)
    df = pd.DataFrame(trades).sort_values(['date', 'entry_time']).reset_index(drop=True) if trades else pd.DataFrame()
    return df, skips


# ── Reporting ──────────────────────────────────────────────────────────────────────────
def max_dd(pnl):
    c = np.cumsum(pnl)
    return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0


def year_table(df, cfg):
    rows = []
    for y, g in df.groupby(pd.to_datetime(df.date).dt.year):
        dd = max_dd(g.net_pnl.values)
        net = g.net_pnl.sum()
        rows.append(dict(Year=y, Trades=len(g), WinPct=round(100 * (g.net_pnl > 0).mean(), 1),
                         GrossPnL=round(g.gross_pnl.sum()), SlippageCost=round(g.slippage.sum()),
                         **{'Brokerage/Tax': round(g.brokerage.sum() + g.taxes.sum())}, NetPnL=round(net), MaxDD=round(dd),
                         RF=round(net / -dd, 2) if dd < 0 else np.nan, Lots=cfg.num_lots, Margin=margin_for(int(y), cfg)))
    return pd.DataFrame(rows)


def report(df, skips, cfg, start, end):
    if df.empty:
        print('  no trades'); return
    yt = year_table(df, cfg)
    print('\n  Year-wise (lot size', 'by date (site)' if cfg.lot_mode == 'site' else cfg.lot_size, f'× {cfg.num_lots} lot, fill={cfg.fill}, same_bar={cfg.same_bar},'
          f' costs: costs.py):')
    print(yt.to_string(index=False))
    net = df.net_pnl.sum(); dd = max_dd(df.net_pnl.values)
    print(f'\n  Total: {len(df)} trades | GrossPnL ₹{df.gross_pnl.sum():,.0f} | SlippageCost ₹{df.slippage.sum():,.0f} | '
          f'Brokerage/Tax ₹{df.brokerage.sum() + df.taxes.sum():,.0f} | Net PnL ₹{net:,.0f} | MaxDD ₹{dd:,.0f} | RF {net / -dd if dd < 0 else float("nan"):.2f} | '
          f'win {100 * (df.net_pnl > 0).mean():.1f}%')
    print(f'  Exit mix: {df.exit_reason.value_counts().to_dict()}  |  leg exits: '
          f'{pd.concat([df.ce_reason, df.pe_reason]).value_counts().to_dict()}')
    if skips:
        why = pd.Series([w for _, w in skips]).value_counts()
        print(f'  Skipped {len(skips)} days: ' + '; '.join(f'{k} ×{v}' for k, v in why.items()))
        print('    e.g. ' + ', '.join(f'{d}' for d, _ in skips[:8]))

    out_dir = os.path.join(HERE, 'trade_logs')
    os.makedirs(out_dir, exist_ok=True)
    fname = f"{cfg.name}_{start}_{end}{('_' + cfg.run_tag) if cfg.run_tag else ''}.csv"
    out_path = os.path.join(out_dir, fname)
    df.to_csv(out_path, index=False)
    print(f"\n  Trade log saved → {out_path}")


def main(cfg=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('start', nargs='?', default='2021-10-01')
    ap.add_argument('end', nargs='?', default='2026-09-30')
    a = ap.parse_args()
    cfg = cfg or Config()
    print(f'{cfg.name}: {asdict(cfg)}')
    start, end = datetime.date.fromisoformat(a.start), datetime.date.fromisoformat(a.end)
    df, skips = run_period(cfg, start, end)
    report(df, skips, cfg, start, end)


if __name__ == '__main__':
    main()
