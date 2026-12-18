"""Straddle, leg SL, midday re-entry if both stopped — NIFTY intraday short ATM straddle.

Rules (defaults in strategy.json):
    Entry : at ENTRY_TIME (09:20) sell the ATM CE and ATM PE of the nearest weekly expiry.
    Stop  : each leg on its own, CE_SL / PE_SL (25) % above its own entry price. The other leg
            rides on. MOVE_OTHER_TO_COST=1 (off by default) moves the survivor's stop to cost.
    Re-entry : at REENTRY_CHECK (12:30), if both legs' stops have filled, sell a fresh straddle at
            the then-ATM strike with the same rules (a separate trade). At most one.
    Exit  : everything still open at EXIT_TIME (15:06).

This is late-morning-straddle-trailing-legs without the trail and with one re-entry, so it runs that engine
(same ATM, entry, stop-fill and cost model; see its docstring) on this folder's strategy.json costs and trade_logs/.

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
        name='straddle_leg_sl_midday_reentry_if_both_stopped',
        entry_time=os.environ.get('ENTRY_TIME', '09:20'),
        exit_time=os.environ.get('EXIT_TIME', '15:06'),
        leg_sl_pct=float(os.environ.get('CE_SL', 25)),
        move_other_to_cost=os.environ.get('MOVE_OTHER_TO_COST', '0') == '1',
        reentry_at=os.environ.get('REENTRY_CHECK', '12:30'),
        entry_px=os.environ.get('ENTRY_PX', 'open'),
        trail_x=1e9, trail_y=0,                    # no trailing
    )


if __name__ == '__main__':
    engine.main(config())
