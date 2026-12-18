"""Expiry-day ₹10-floor option selling — NIFTY weekly expiry day, the cheapest OTM call and put priced ₹10 or more.

Variant of expiry-penny-option-short: same rules, but each leg is the OTM option of the expiring weekly
with the lowest price at or above TARGET_PREMIUM (10.0) at ENTRY_TIME (09:30), instead of the one closest to ₹1.
    Stop  : each leg on its own at SL_MULTIPLE (2) x its sale price.
    Exit  : no target; whatever is open is bought back at the session's last print.

Runs the late-morning-straddle-trailing-legs engine on this folder's strategy.json costs and trade_logs/.

    python backtest.py 2021-10-01 2026-09-30
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    'straddle_engine', os.path.join(os.path.dirname(HERE), 'late-morning-straddle-trailing-legs', 'backtest.py'))
engine = importlib.util.module_from_spec(_spec)
sys.modules['straddle_engine'] = engine            # worker processes look the module up by name
_spec.loader.exec_module(engine)
engine.use_strategy(HERE)


def config():
    return engine.Config(
        name='expiry_day_sell_min_rs10_otm_sl_2x',
        entry_time=os.environ.get('ENTRY_TIME', '09:30'),
        exit_time=os.environ.get('EXIT_TIME', '15:30'),          # no 15:30 bar: the last print before it
        leg_sl_pct=100 * (float(os.environ.get('SL_MULTIPLE', 2.0)) - 1),
        entry_px=os.environ.get('ENTRY_PX', 'open'),
        target_premium=float(os.environ.get('TARGET_PREMIUM', 10.0)),
        min_premium=float(os.environ.get('MIN_PREMIUM', 0.3)),
        selection=os.environ.get('SELECTION', 'lowest_ge'),
        expiry_day_only=True,
        trail_x=1e9, trail_y=0,                    # no trailing
    )


if __name__ == '__main__':
    engine.main(config())
