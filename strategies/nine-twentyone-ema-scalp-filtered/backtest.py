"""EMA 9 / 21 scalp with higher-timeframe, volume and chop filters — NIFTY near-month futures, intraday.

Rules (defaults in strategy.json):
    Bars  : BAR_MINUTES (3) bars (and 15-min bars for filters) of NIFTY_F1 from 09:15, continuous; EMA(FAST 9), EMA(SLOW 21).
    Signal: a bar closes with EMA9 crossing EMA21, and: the candle is green (long) / red (short); its volume beats each of the
            VOL_BARS (3) before it; trend — close vs the session VWAP, or the last two completed 15-min bars made higher highs
            and lows (lower, for a short); no chop — the last CHOP_BARS (4) completed 15-min bars span > CHOP_PCT (0.2) % of
            price; not stretched — close within MAX_DIST_PCT (0.15) % of EMA21; outside 09:15-09:30 and 11:30-13:00, by
            LAST_ENTRY (14:45); not a weekly expiry day (SKIP_EXPIRY_DAY).
    Entry : 2 × LOTS_PER_HALF (1) lots at the next trade; one trade at a time.
    Stop  : the crossover candle's low (high); if its range > WIDE_MULT (2) × the 10 bars' average, the previous candle's.
    Targets: half 1 at T1_R (1.5) R; half 2 at T2_R (2.5) R, its stop moving to entry once T1 trades. EXIT_TIME 15:15.

    python backtest.py 2021-10-01 2026-09-30
"""
import datetime
import os
import sys
from dataclasses import dataclass

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fut_common as fc                       # noqa: E402
import intra_options as io                    # noqa: E402
import ta                                     # noqa: E402
from costs import strategy_charges           # noqa: E402

CHARGES = strategy_charges(HERE)


@dataclass
class Config:
    name: str = 'ema_9_21_scalp_htf_volume_filters'
    fast: int = int(os.environ.get('FAST', 9))
    slow: int = int(os.environ.get('SLOW', 21))
    bar_minutes: int = int(os.environ.get('BAR_MINUTES', 3))
    vol_bars: int = int(os.environ.get('VOL_BARS', 3))
    chop_bars: int = int(os.environ.get('CHOP_BARS', 4))
    chop_pct: float = float(os.environ.get('CHOP_PCT', 0.2))
    max_dist_pct: float = float(os.environ.get('MAX_DIST_PCT', 0.15))
    wide_mult: float = float(os.environ.get('WIDE_MULT', 2.0))
    t1_r: float = float(os.environ.get('T1_R', 1.5))
    t2_r: float = float(os.environ.get('T2_R', 2.5))
    last_entry: str = os.environ.get('LAST_ENTRY', '14:45')
    exit_time: str = os.environ.get('EXIT_TIME', '15:15')
    skip_expiry_day: bool = os.environ.get('SKIP_EXPIRY_DAY', '1') != '0'
    lots_per_half: int = int(os.environ.get('LOTS_PER_HALF', 1))
    lot_mode: str = os.environ.get('LOT_MODE', 'fixed')
    run_tag: str = os.environ.get('RUN_TAG', '')


def run_period(cfg, start, end):
    m1 = fc.load('NIFTY_F1')
    m1 = m1[(m1.index.date >= start - datetime.timedelta(days=10)) & (m1.index.date <= end)]
    b = fc.session_bars(m1, cfg.bar_minutes)
    f, s = ta.ema(b.Close, cfg.fast), ta.ema(b.Close, cfg.slow)
    b15 = fc.session_bars(m1, 15)
    vw = ta.vwap(m1)
    rng10 = (b.High - b.Low).rolling(10).mean().shift()
    expiry_days = {io.last_session(l) for d in io.sessions(start, end) for l in io.lx()[d][:1]}
    T = datetime.time.fromisoformat
    trades, busy = [], None
    for i in range(cfg.vol_bars + 1, len(b)):
        ct = b.close_ts.iloc[i]
        d = ct.date()
        if d < start or (busy is not None and ct < busy) or (cfg.skip_expiry_day and d in expiry_days):
            continue
        tt = ct.time()
        if tt <= T('09:30') or T('11:30') < tt <= T('13:00') or tt > T(cfg.last_entry):
            continue
        up = f.iloc[i] > s.iloc[i] and f.iloc[i - 1] <= s.iloc[i - 1]
        dn = f.iloc[i] < s.iloc[i] and f.iloc[i - 1] >= s.iloc[i - 1]
        if not (up or dn):
            continue
        side = 1 if up else -1
        r = b.iloc[i]
        if (r.Close > r.Open) != (side > 0):
            continue
        if not all(r.Volume > b.Volume.iloc[i - j] for j in range(1, cfg.vol_bars + 1)):
            continue
        v = vw[vw.index < ct]
        h15 = b15[(b15.close_ts <= ct) & (b15.index.date == d)].tail(max(2, cfg.chop_bars))
        hh = len(h15) >= 2 and ((h15.High.iloc[-1] > h15.High.iloc[-2] and h15.Low.iloc[-1] > h15.Low.iloc[-2]) if side > 0 else
                               (h15.High.iloc[-1] < h15.High.iloc[-2] and h15.Low.iloc[-1] < h15.Low.iloc[-2]))
        trend = (len(v) and ((r.Close > v.iloc[-1]) if side > 0 else (r.Close < v.iloc[-1]))) or hh
        ch = b15[b15.close_ts <= ct].tail(cfg.chop_bars)
        if not trend or len(ch) < cfg.chop_bars or (ch.High.max() - ch.Low.min()) / r.Close * 100 <= cfg.chop_pct:
            continue
        if abs(r.Close / s.iloc[i] - 1) * 100 > cfg.max_dist_pct:
            continue
        wide = (r.High - r.Low) > cfg.wide_mult * rng10.iloc[i]
        stop = (b.Low.iloc[i - 1] if wide else r.Low) if side > 0 else (b.High.iloc[i - 1] if wide else r.High)
        g = m1[m1.index.date == d]
        ep, et = fc.price_at(g, ct)
        if ep is None or (ep - stop) * side <= 0:
            continue
        R = abs(ep - stop)
        t_end = pd.Timestamp(f'{d} {cfg.exit_time}')
        qty = fc.lot(d, cfg.lot_mode) * cfg.lots_per_half
        x1 = fc.exit_scan(g, et, side, stop, ep + side * cfg.t1_r * R, t_end, 'leg stop (candle)', f'leg T1 {cfg.t1_r:g}R', f'time {cfg.exit_time}')
        trades.append(fc.trade_row(CHARGES, et, x1[0], side, ep, x1[1], x1[2], qty))
        if x1[2].startswith('leg T1'):
            pre = fc.exit_scan(g, et, side, stop, ep + side * cfg.t2_r * R, x1[0], 'leg stop (candle)', f'leg T2 {cfg.t2_r:g}R', 'x')
            if pre[2] != 'x':
                x2 = pre
            else:
                x2 = fc.exit_scan(g, x1[0] + pd.Timedelta(minutes=1), side, ep, ep + side * cfg.t2_r * R, t_end, 'leg stop to cost',
                                  f'leg T2 {cfg.t2_r:g}R', f'time {cfg.exit_time}')
        else:
            x2 = fc.exit_scan(g, et, side, stop, ep + side * cfg.t2_r * R, t_end, 'leg stop (candle)', f'leg T2 {cfg.t2_r:g}R', f'time {cfg.exit_time}')
        trades.append(fc.trade_row(CHARGES, et, x2[0], side, ep, x2[1], x2[2], qty))
        busy = max(x1[0], x2[0])
    return pd.DataFrame(trades)


if __name__ == '__main__':
    fc.cli(HERE, Config, run_period)
