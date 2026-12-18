"""Shared pieces for the NIFTY-futures strategies in this folder.

Data: NIFTY_F1 (rolled near-month future), NIFTY spot and INDIAVIX 1-minute bars from the
nsefo_lake data lake, cached under data_cache/ on first use (rebuild: python fut_common.py).
Bars are left-labelled, as in the options archive: the bar labelled T covers [T, T+1min), so
the price known at instant T is the open of bar T (or the close of bar T-1).

    import fut_common as fc
    f1 = fc.load('NIFTY_F1')                      # 1-min OHLCV
    b5 = fc.session_bars(f1, 5)                   # 5-min bars anchored at 09:15, + 'close_ts'
    px = fc.price_at(f1, ts)                      # open of the 1-min bar at ts (the next tick)
    row = fc.trade_row(ch, entry_ts, exit_ts, side, entry_px, exit_px, reason, qty)
    fc.report(df, name, start, end, out_dir)      # year table + trade log
    fc.fii_cash()                                 # FII net cash flow per date (nsefo-lake fii-cash)
    # participant-wise OI (FII / client positions): nse_participant_oi.load()
"""
import datetime
import json
import os
import sys

import numpy as np
import pandas as pd
from nsefo_lake import config as lake_config
from nsefo_lake.bars import load_bars
from nsefo_lake.options import load_day as lake_load_day

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, 'data_cache')
sys.path.insert(0, HERE)
from costs import nifty_lot, trade_costs  # noqa: E402

MARGIN_PCT = 0.12          # approximate NIFTY futures margin (SPAN + exposure) as a share of contract value


def refresh(start='2021-06-01', end=None):
    """(Re)build the data_cache copies of NIFTY_F1, NIFTY and INDIAVIX from the lake."""
    os.makedirs(CACHE, exist_ok=True)
    for s in ('NIFTY_F1', 'NIFTY', 'INDIAVIX'):
        df = load_bars(s, start, end)
        df.to_parquet(os.path.join(CACHE, f'{s.lower()}_1min.parquet'))
        print(f'  {s}: {len(df)} bars, {df.index.min()} → {df.index.max()}')


def load_cached(symbol, start='2021-06-01', end=None):
    """1-min bars of any symbol the lake holds (indexes_data_lake / futures_data_lake), cached in data_cache on first use."""
    path = os.path.join(CACHE, f'{symbol.lower()}_1min.parquet')
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        df = load_bars(symbol, start, end)
        if df.empty:
            raise FileNotFoundError(f'{symbol}: no 1-min bars in the data lake')
        df.to_parquet(path)
    return pd.read_parquet(path)


def load(symbol='NIFTY_F1'):
    df = load_cached(symbol)
    return df[(df.index.time >= datetime.time(9, 15)) & (df.index.time < datetime.time(15, 30))]


def session_bars(m1, minutes):
    """n-minute bars anchored at 09:15 each session, left-labelled; close_ts = when the bar is complete."""
    mins = m1.index.hour * 60 + m1.index.minute
    label = m1.index.normalize() + pd.to_timedelta(555 + (mins - 555) // minutes * minutes, unit='min')
    b = m1.groupby(label).agg(Open=('Open', 'first'), High=('High', 'max'), Low=('Low', 'min'), Close=('Close', 'last'), Volume=('Volume', 'sum'))
    b['close_ts'] = np.minimum(b.index + pd.Timedelta(minutes=minutes), b.index.normalize() + pd.Timedelta(hours=15, minutes=30))
    return b


def price_at(m1, ts):
    """Open of the 1-min bar at ts, else the next bar's open that session (None if none)."""
    i = m1.index.searchsorted(ts)
    if i < len(m1) and m1.index[i].date() == ts.date():
        return float(m1.Open.iloc[i]), m1.index[i]
    return None, None


def trade_row(ch, entry_ts, exit_ts, side, entry_px, exit_px, reason, qty, rolls=0, **extra):
    """side +1 long / -1 short; costs from costs.py (futures rates, 2 orders + 2 per roll)."""
    d = entry_ts.date()
    gross = (exit_px - entry_px) * side * qty
    sell, buy = (exit_px * qty, entry_px * qty) if side > 0 else (entry_px * qty, exit_px * qty)
    sell, buy = sell * (1 + rolls), buy * (1 + rolls)          # each roll turns over the position once more
    brk, tax, slip = trade_costs(ch, d, sell=sell, buy=buy, orders=2 + 2 * rolls, qty=qty, kind='future')
    return dict(date=d, entry_time=entry_ts, exit_time=exit_ts, side='long' if side > 0 else 'short',
                entry_px=round(entry_px, 2), exit_px=round(exit_px, 2), exit_reason=reason, qty=qty, orders=2 + 2 * rolls, **extra,
                gross_pnl=round(gross, 2), slippage=slip, brokerage=brk, taxes=tax,
                net_pnl=round(gross - slip - brk - tax, 2), margin=round(MARGIN_PCT * entry_px * qty))


_ADJ = None


def load_adjusted():
    """NIFTY_F1 1-min bars back-adjusted across F1's contract switches, so a position held across a
    roll is priced on one continuous series (prices before a switch are shifted by that switch's
    calendar spread). The new contract's price at the old one's last close is taken as NIFTY spot's
    close plus the new contract's opening basis (F1 open − spot open next session). Returns
    (bars, roll_days): count rolls a position spans with n_rolls(roll_days, entry_ts, exit_ts)."""
    global _ADJ
    if _ADJ is None:
        f, n = load('NIFTY_F1'), load('NIFTY')
        days = sorted(set(f.index.date))
        rolls = sorted(r for r in f1_roll_days() if r in set(days))
        fo = f.groupby(f.index.date).Open.first()
        fc_ = f.groupby(f.index.date).Close.last()
        so = n.groupby(n.index.date).Open.first()
        sc = n.groupby(n.index.date).Close.last()
        adj = pd.Series(0.0, index=f.index)
        dates = np.array(f.index.date)
        for r in rolls:
            i = days.index(r)
            if i + 1 >= len(days) or r not in sc or days[i + 1] not in so:
                continue
            nxt = days[i + 1]
            spread = (sc[r] + fo[nxt] - so[nxt]) - fc_[r]       # new-contract minus old at the old one's last close
            adj[dates <= r] += spread
        a = f.copy()
        for c in ('Open', 'High', 'Low', 'Close'):
            a[c] = f[c] + adj
        _ADJ = (a, rolls)
    return _ADJ


def n_rolls(rolls, entry_ts, exit_ts):
    """Roll days strictly inside a holding period (the position carried past that session's close)."""
    return sum(1 for r in rolls if entry_ts.date() <= r < exit_ts.date())


def run_schedule(m1, schedule, charges, lot_mode, roll_time='15:15', end_ts=None, carry=False):
    """Positional futures from a schedule of position changes: [(ts, size, reason)] — at instant ts
    (the open of the 1-min bar at / after it) the position becomes `size` lots (+ long, − short, 0
    flat); an optional 4th item is the fill price to use instead (a stop / stop-entry level). A changed size closes the old position as a trade (reason) and opens the new one. On an
    F1 roll day an open position closes at roll_time ("monthly roll") and reopens, same size, at the
    next session's first bar (a change scheduled in between just changes that size). Anything open at
    end_ts (default: the last bar) closes "end of test". Prices are NIFTY_F1's own, never carried
    across a roll. carry=True instead holds through rolls on the series given (pass load_adjusted()'s),
    each trade row paying 2 more orders per roll it spans."""
    rolls = set(f1_roll_days())
    roll_list = sorted(rolls)
    end_ts = end_ts or m1.index[-1]
    days = sorted(set(m1.index.date))
    first = m1.groupby(m1.index.date).apply(lambda g: g.index[0])
    events = [(x[0], 1, 'set', x[1], (x[2], x[3] if len(x) > 3 else None)) for x in schedule if x[0] <= end_ts]
    for k, d in enumerate(days):
        if d in rolls and k + 1 < len(days) and not carry:
            events.append((pd.Timestamp(f'{d} {roll_time}'), 0, 'roll', None, 'monthly roll'))
            events.append((first[days[k + 1]], 2, 'reopen', None, 'reopen'))     # after any change at that tick
    events.sort(key=lambda x: (x[0], x[1]))
    trades, blocks, pending = [], [], None      # blocks = [(size, entry_ts, entry_px)] in entry order

    def size():
        return sum(b[0] for b in blocks)

    def close(b, ts, px, why):
        n, et, ep = b
        trades.append(trade_row(charges, et, ts, 1 if n > 0 else -1, ep, px, why, lot(et.date(), lot_mode) * abs(n),
                                rolls=n_rolls(roll_list, et, ts) if carry else 0))

    for ts, _, kind, n, why in events:
        if ts > end_ts:
            break
        i = m1.index.searchsorted(ts)
        if i >= len(m1):
            break
        px, t = float(m1.Open.iloc[i]), m1.index[i]
        if kind == 'roll':
            if blocks and t.date() == ts.date():
                pending = size()
                for b in blocks:
                    close(b, t, px, why)
                blocks = []
            continue
        if kind == 'reopen':
            if pending:
                blocks = [(pending, t, px)]
            pending = None
            continue
        if pending is not None:
            pending = n or None
            continue
        why, fill = why
        if fill is not None:
            px = fill
        cur = size()
        if n == cur:
            continue
        if cur and (n == 0 or (n > 0) != (cur > 0)):          # flat or reverse: close everything
            for b in blocks:
                close(b, t, px, why)
            blocks, cur = [], 0
        if abs(n) > abs(cur):                                   # add a block
            blocks.append((n - cur, t, px))
        else:                                                   # reduce: newest blocks first
            while blocks and abs(size()) > abs(n):
                b = blocks.pop()
                keep = n - size()
                if keep and (keep > 0) == (b[0] > 0) and abs(keep) < abs(b[0]):
                    close((b[0] - keep, b[1], b[2]), t, px, why)
                    blocks.append((keep, b[1], b[2]))
                else:
                    close(b, t, px, why)
    if blocks:
        k = m1.index.searchsorted(end_ts, side='right') - 1
        for b in blocks:
            close(b, m1.index[k], float(m1.Close.iloc[k]), 'end of test')
    return pd.DataFrame(trades)


def exit_scan(g, et, side, stop, tgt, t_end, stop_why='stop', tgt_why='target', time_why='time'):
    """Intraday exit on 1-min bars from entry minute et: stop / target at the level (or the worse / better
    open on a gap), a minute touching both is a stop, the entry minute itself is checked for the stop only;
    else the open of the t_end bar (the session's last close if there is none). Either level may be None.
    Returns (exit_ts, exit_px, reason)."""
    w = g[(g.index >= et) & (g.index < t_end)]
    for t, o, h, l in zip(w.index, w.Open.values, w.High.values, w.Low.values):
        if stop is not None and ((l <= stop) if side > 0 else (h >= stop)):
            return t, (stop if t == et else (min(stop, o) if side > 0 else max(stop, o))), stop_why
        if t != et and tgt is not None and ((h >= tgt) if side > 0 else (l <= tgt)):
            return t, (max(tgt, o) if side > 0 else min(tgt, o)), tgt_why
    x = g[g.index >= t_end]
    if len(x):
        return x.index[0], float(x.Open.iloc[0]), time_why
    return g.index[-1], float(g.Close.iloc[-1]), time_why


def hold_rolled(ch, by_day, days, rolls, side, et, ep, exit_day, exit_reason, qty):
    """Trade rows for a futures position held from (et, ep) to exit_day's last print: at every F1 roll day inside the hold it
    closes at that session's last print ("expiry") and re-opens at the next session's first print (no next-month 1-min before
    Aug 2026 to re-open at the close)."""
    rows = []
    for r in sorted(x for x in rolls if et.date() <= x < exit_day):
        g = by_day[r]
        if g.index[-1] > et:
            rows.append(trade_row(ch, et, g.index[-1], side, ep, float(g.Close.iloc[-1]), 'expiry', qty))
        nx = days[days.index(r) + 1]
        et, ep = by_day[nx].index[0], float(by_day[nx].Open.iloc[0])
    g = by_day[exit_day]
    rows.append(trade_row(ch, et, g.index[-1], side, ep, float(g.Close.iloc[-1]), exit_reason, qty))
    return rows


def cli(here, Config, run_period, note=''):
    """Standard command line: [start end]. run_period(cfg, start, end) -> DataFrame of trade_row()s."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('start', nargs='?', default='2021-10-01')
    ap.add_argument('end', nargs='?', default='2026-09-30')
    a = ap.parse_args()
    from dataclasses import asdict
    cfg = Config()
    print(f'{cfg.name}: {asdict(cfg)}')
    out_dir = os.path.join(here, 'trade_logs')
    start, end = datetime.date.fromisoformat(a.start), datetime.date.fromisoformat(a.end)
    report(run_period(cfg, start, end), cfg.name, start, end, out_dir, note=note, run_tag=getattr(cfg, 'run_tag', ''))


def max_dd(pnl):
    c = np.cumsum(pnl)
    return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0


def report(df, name, start, end, out_dir, note='', run_tag=''):
    if df.empty:
        print('  no trades'); return
    rows = []
    for y, g in df.groupby(pd.to_datetime(df.date).dt.year):
        dd, net = max_dd(g.net_pnl.values), g.net_pnl.sum()
        rows.append(dict(Year=y, Trades=len(g), WinPct=round(100 * (g.net_pnl > 0).mean(), 1),
                         GrossPnL=round(g.gross_pnl.sum()), SlippageCost=round(g.slippage.sum()),
                         **{'Brokerage/Tax': round(g.brokerage.sum() + g.taxes.sum())}, NetPnL=round(net), MaxDD=round(dd),
                         RF=round(net / -dd, 2) if dd < 0 else np.nan, Lots=1, Margin=round(g.margin.mean())))
    print(f'\n  Year-wise (qty {int(df.qty.iloc[0])}, costs: costs.py{", " + note if note else ""}):')
    print(pd.DataFrame(rows).to_string(index=False))
    net, dd = df.net_pnl.sum(), max_dd(df.net_pnl.values)
    print(f'\n  Total: {len(df)} trades | GrossPnL ₹{df.gross_pnl.sum():,.0f} | SlippageCost ₹{df.slippage.sum():,.0f} | '
          f'Brokerage/Tax ₹{df.brokerage.sum() + df.taxes.sum():,.0f} | Net PnL ₹{net:,.0f} | MaxDD ₹{dd:,.0f} | '
          f'RF {net / -dd if dd < 0 else float("nan"):.2f} | win {100 * (df.net_pnl > 0).mean():.1f}% | worst trade ₹{df.net_pnl.min():,.0f}')
    print(f'  Exit mix: {df.exit_reason.value_counts().to_dict()}')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{name}_{start}_{end}{('_' + run_tag) if run_tag else ''}.csv")
    df.to_csv(out_path, index=False)
    print(f"\n  Trade log saved → {out_path}")



def fii_cash():
    """date -> FII net cash-market flow (Rs crore). Published each evening, so a session's
    figure is usable from the next session on."""
    df = pd.read_csv(lake_config.fii_file(), parse_dates=['date'])
    return df.set_index(df.date.dt.date).fii_net.sort_index()


def monthly_expiries():
    """[(contract label date, last trading day)] for every NIFTY monthly series in the options
    lake (the month's latest listed label; a preponed expiry trades last before its label)."""
    from listed_expiries import listed_expiries
    lx = listed_expiries()
    days = sorted(lx)
    by_month = {}
    for e in sorted({e for v in lx.values() for e in v}):
        by_month[(e.year, e.month)] = e
    out = []
    for lab in sorted(by_month.values()):
        ds = [d for d in days if d <= lab and lab in lx[d]]
        if ds:
            out.append((lab, max(ds)))
    return out


def f1_roll_days():
    """The last session of each monthly contract as NIFTY_F1 carries it. F1 moves to the next
    month the session after the exchange expiry, except where its own calendar was early (Apr
    2025: it switched on the 25th, the contract expired on the 30th); that switch shows as a jump
    of the day's median basis (F1 - spot), so the roll day is the session before the jump."""
    f, n = load('NIFTY_F1'), load('NIFTY')
    j = pd.concat([f.Close, n.Close], axis=1, keys=['f', 's'], sort=True).dropna()
    basis = (j.f - j.s).groupby(j.index.date).median()
    days = list(basis.index)
    out = set()
    for _, last in monthly_expiries():
        if last not in basis.index:
            continue
        i = days.index(last)
        roll = last
        for k in range(max(1, i - 6), i + 1):
            if basis.iloc[k] - basis.iloc[k - 1] > 50 and basis.iloc[k] > 50:
                roll = days[k - 1]
                break
        out.add(roll)
    return out


def parity_forward(ts, label):
    """Forward of the NIFTY contract expiring on `label`, known at instant ts: median of
    K + C - P over the 3 listed strikes nearest spot, from the 1-minute bar ending at ts."""
    d = ts.date()
    pre = f"NIFTY{label.day:02d}{label.strftime('%b').upper()}{label.strftime('%y')}"
    _, ch = lake_load_day(d, user_filters=[('symbol', '>=', pre), ('symbol', '<', pre + 'Z')])
    at = ch[(ch.index == ts - pd.Timedelta(minutes=1)) & ch.symbol.str.startswith(pre)]
    if at.empty:
        return None
    spot = float(at.underlying_price.iloc[0])
    px = dict(zip(at.symbol, at.Close))
    ks = sorted({int(x[len(pre):-2]) for x in at.symbol}, key=lambda k: abs(k - spot))
    f = [k + px[f'{pre}{k}CE'] - px[f'{pre}{k}PE'] for k in ks if f'{pre}{k}CE' in px and f'{pre}{k}PE' in px][:3]
    return float(np.median(f)) if f else None


def lot(d, mode):
    return nifty_lot(d) if mode == 'site' else 65


if __name__ == '__main__':
    refresh()
