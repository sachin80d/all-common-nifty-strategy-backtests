"""Short straddle, leg SL, move the other leg to cost — NIFTY intraday short ATM straddle.

Rules (defaults in strategy.json):
    Entry : at ENTRY_TIME (09:20) sell the ATM CE and ATM PE of the nearest weekly expiry.
    Stop  : each leg on its own, LEG_SL (25) % above its own entry price (SL_UNIT points: option
            points). Once either leg's stop fills, the other leg's stop moves to its own entry
            price (+ COST_BUFFER_PCT, default 0), checked from the next minute.
    Exit  : everything still open at EXIT_TIME (15:10). One straddle a day, no re-entry.

This is late-morning-straddle-trailing-legs without the trail and with SL-to-cost, so it runs that engine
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
        name='short_straddle_leg_sl_move_other_to_cost',
        entry_time=os.environ.get('ENTRY_TIME', '09:20'),
        exit_time=os.environ.get('EXIT_TIME', '15:10'),
        leg_sl_pct=float(os.environ.get('LEG_SL', 25)),
        move_other_to_cost=True,
        entry_px=os.environ.get('ENTRY_PX', 'open'),
        trail_x=1e9, trail_y=0,                    # no trailing
    )


if __name__ == '__main__':
    engine.main(config())
