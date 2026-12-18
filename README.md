# All common NIFTY strategy backtests (5 years)

Don't go by 1 years tests. They work a year and then they cause more damage unless you know what regime to trade in.

Trading strategies for NIFTY options and futures get shared widely. They are usually shown with
about one year of results, often a good year. This repo backtests 223 of the commonly shared ones
over five years of 1-minute data, October 2021 to September 2026. It charges every trade full
costs: taxes, brokerage and measured slippage.

For each strategy it also works out the lot size it needs before costs stop eating the profit, and
how much capital that ties up. Some strategies only look good at one lot because brokerage is left
out. Others never cover their costs at any retail size.

The results are published as one static page: *https://all-common-nifty-strategy-backtests.vercel.app/*

## What the page shows for each strategy

- **Results.** Net P&L over the full backtest, with a switch to the last 12 months only. You can
  tick taxes, brokerage and slippage on or off, change brokerage per order, and change the lot
  count. The page also shows the equity curve, a month-by-month grid, a year-by-year table
  (GrossPnL, SlippageCost, Brokerage/Tax, NetPnL) and drawdown.
- **Lot size and capital.** Brokerage is charged per order, so it stays the same whatever the lot
  count. P&L, taxes and slippage grow with lots. The page finds:
  - the breakeven lot count, where the profit left after taxes and slippage first covers brokerage;
  - the smallest lot count at which brokerage is at most 10% of that profit, capped at a
    retail-sized 10 lots or ₹10 lakh;
  - the capital that lot count ties up, and the return on it.
- **Questions.** Answers worked out from the strategy's own backtest:
  - Does it make money after costs?
  - Is the last year a fair picture of it?
  - How many lots does it need to cover brokerage?
  - How much capital does that take?
  - How much of the profit do costs take?

  Hand-written notes are added per strategy over time.
- **Settings and rules.** The defaults the backtest used, and the rules as implemented. The rules
  come from the backtest's own docstring.

## Layout

```
strategies/
  <strategy-id>/
    backtest.py        the backtest; its docstring states the rules and execution model
    strategy.json      name, description, settings, cost model, capital per lot, notes
    trade_logs/        the full-period trade log the page is built from
  fut_common.py        futures bars, sessions, rolls, trade rows, reporting
  intra_options.py     one session of an option chain, for intraday option strategies
  pos_options.py       option chains for positional strategies
  far_month.py         next-month monthly series, for 45-DTE strategies
  costs.py             the cost model (statutory rates by date, brokerage, slippage)
  greeks.py, ta.py     Black-76 greeks; indicators
site/
  build.py             builds site/web/index.html from strategies/
  template.html        the page
  web/                 the built page and its vercel.json (what gets deployed)
```

## Data

Every backtest reads 1-minute NIFTY spot, futures, India VIX and option bars from a parquet data
lake built with the companion repo
[india-stockmarket-nse-sensex-future-options-datalake](https://github.com/sachin80d/india-stockmarket-nse-sensex-future-options-datalake)
(`nsefo_lake`). That repo downloads the data from Zerodha, Dhan and Upstox and lays it out the way
these backtests expect. A few strategies also use the NSE F&O bhavcopy, NSE participant-wise
open interest or the daily FII cash figure, which the same package downloads.

No market data is committed here. The trade logs are committed, so the page can be rebuilt
without any data.

## Running a backtest

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

export NSEFO_LAKE_ROOT=~/nse_fo_lake          # the data lake root, see the data lake repo
cd strategies/opening-quarter-hour-breakout
python backtest.py 2021-10-01 2026-09-30
```

Each run prints a year-wise table and saves its trade log to `trade_logs/`. Settings can be
overridden with environment variables named as in the strategy's `Config` (for example
`STOP_PCT=0.7`), and `RUN_TAG=x` keeps an experiment's log separate. The first run builds
`strategies/data_cache/` from the lake. Delete that folder after you extend the lake, so it is
rebuilt.

Sizing convention: one lot of 65 throughout. The page scales P&L to other lot counts, with
brokerage kept per order.

## Building and deploying the page

```bash
python site/build.py            # writes site/web/index.html (about 11 MB, self-contained)
```

To deploy on Vercel, set the project's root directory to `site/web`. `vercel.json` there turns
off the build and install steps, so the page is served as a static file. The built page is
committed, so Vercel needs no Python.

## Adding notes to a strategy

The Questions section takes hand-written entries from `strategy.json`:

```json
"notes": [
  {"q": "Why does it skip budget week?", "a": "..."}
]
```

Write notes in your own words. Do not paste text from where a strategy was published.

## Caveats

- These are backtests on historical 1-minute bars: fills happen at bar prices, plus the measured
  slippage. Real fills, liquidity in far strikes, and margin calls can differ.
- Where the data does not reach a strike a strategy needs, that trade or week is skipped and the
  run reports it. Trades are never filled in from elsewhere.
- Capital per lot is an approximation (exchange margin at NIFTY around 25,000, or the peak
  premium paid for option buyers).
- Nothing here is investment advice. Past results do not predict future ones.

## License

MIT, see [LICENSE](LICENSE). The fonts in `site/fonts/` are under the SIL Open Font License
(see `site/fonts/LICENSE.md`).
