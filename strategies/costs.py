"""Cost model every backtest charges, so results are comparable across strategies.

Per trade:
    brokerage = orders × brokerage_per_order × (1 + GST)                 (₹20/order, 18% GST)
    taxes     = STT on sell turnover + exchange and SEBI fees on turnover
                + stamp duty on buy turnover + GST on the exchange and SEBI fees,
                at the statutory rates in force on the trade date
    slippage  = fills × the strategy's measured bid-ask slippage per fill, rescaled from the
                lot it was measured on (`ref_lot`) to the quantity traded

The per-strategy numbers (brokerage per order, slippage per fill, reference lot) live in each
strategy folder's strategy.json under "costs".

    from costs import strategy_charges, trade_costs
    ch = strategy_charges(HERE)                   # reads HERE/strategy.json
    brk, tax, slip = trade_costs(ch, d, sell=..., buy=..., orders=4, qty=65)
"""
import datetime
import json
import os

# (rate, in force before this date); the last entry has no end date. Exchange rates include
# NSE's investor-protection fee (₹0.5/lakh options, ₹0.1/lakh futures).
STT_SELL = {'option': [(0.0005, datetime.date(2023, 4, 1)), (0.000625, datetime.date(2024, 10, 1)),
                       (0.001, datetime.date(2026, 4, 1)), (0.0015, None)],
            'future': [(0.0001, datetime.date(2023, 4, 1)), (0.000125, datetime.date(2024, 10, 1)),
                       (0.0002, datetime.date(2026, 4, 1)), (0.0005, None)]}
EXCHANGE = {'option': [(0.000535, datetime.date(2024, 10, 1)), (0.0003553, None)],
            'future': [(0.00002, datetime.date(2024, 10, 1)), (0.0000183, None)]}
STAMP_BUY = {'option': 0.00003, 'future': 0.00002}
SEBI = 1e-6
GST = 0.18


def _rate(table, d):
    return next(r for r, until in table if until is None or d < until)


def nifty_lot(d):
    """NIFTY's exchange lot size on date d (75 until the Dec-2025 revision, 65 after)."""
    return 75 if d < datetime.date(2025, 12, 31) else 65


def strategy_charges(strategy_dir):
    with open(os.path.join(strategy_dir, 'strategy.json')) as f:
        c = json.load(f)['costs']
    return dict(brokerage_per_order=float(c['brokerage_per_order']), gst=GST,
                slippage_per_fill=max(0.0, float(c['slippage_per_fill'])),
                slippage_measured=bool(c['slippage_measured']), ref_lot=float(c['ref_lot']))


def taxes(d, sell, buy, kind='option'):
    """Statutory charges on one trade; sell / buy are rupee turnover (price × qty), kind is
    'option' (premium) or 'future' (contract value)."""
    turnover = sell + buy
    fees = (_rate(EXCHANGE[kind], d) + SEBI) * turnover
    return _rate(STT_SELL[kind], d) * sell + STAMP_BUY[kind] * buy + fees * (1 + GST)


def trade_costs(ch, d, sell, buy, orders, qty, kind='option'):
    """(brokerage incl. GST, taxes, slippage) in rupees for one trade."""
    brk = orders * ch['brokerage_per_order'] * (1 + ch['gst'])
    slip = orders * ch['slippage_per_fill'] * qty / ch['ref_lot']
    return round(brk, 2), round(taxes(d, sell, buy, kind), 2), round(slip, 2)
