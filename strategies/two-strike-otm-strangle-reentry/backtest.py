"""OTM-offset strangle, combined target / stop, re-entry — NIFTY intraday.

Rules (defaults in strategy.json): at ENTRY_TIME (09:20) sell the call STRIKES_OTM (2)
strikes above ATM and the put 2 below, nearest weekly, 1 each; target: call + put cost TARGET_PCT (20) %
less than the credit; stop: SL_MULTIPLIER (1.5) × the credit (combined, both legs together); after a
target / stop a fresh strangle (new ATM) REENTRY_DELAY_S (60 s) later, ≤ MAX_ENTRIES (2) a day, none after
NO_ENTRY_AFTER (14:30); EXIT_TIME 15:15.

This is straddle-joint-target-stop-reentry with offset strikes, so it runs that file's engine
(same entry, combined-value test at each minute's open / close, fills and costs) on this folder.

    python backtest.py 2021-10-01 2026-09-30
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    'combined_engine', os.path.join(os.path.dirname(HERE), 'straddle-joint-target-stop-reentry', 'backtest.py'))
engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(engine)
engine.HERE = HERE
engine.CHARGES = engine.strategy_charges(HERE)



def config_cls():
    import dataclasses
    return dataclasses.make_dataclass('Config', [
        ('name', str, dataclasses.field(default='otm_offset_strangle_combined_target_sl_reentry')),
        ('strikes_otm', int, dataclasses.field(default=int(os.environ.get('STRIKES_OTM', 2)))),
        ('max_entries', int, dataclasses.field(default=int(os.environ.get('MAX_ENTRIES', 2)))),
    ], bases=(engine.Config,))


if __name__ == '__main__':
    engine.fc.cli(HERE, config_cls(), engine.run_period)
