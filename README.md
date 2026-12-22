# Nifty 500 Momentum Backtest

## Portal

```
streamlit run app.py
```

Opens an interactive backtest UI at http://localhost:8501 with live-adjustable
parameters: number of stocks held, rebalancing period, trailing-return
lookback, skip period, price filter, and a toggle for point-in-time index
membership. Shows equity curve, drawdown, current holdings, and lets you
download the monthly returns.

## Saved Strategies (public)

A sidebar section lets ANYONE save the current Momentum Backtest
configuration under a name, and anyone can browse any saved strategy's
entries/exits over the trailing 6 months plus current positions --
recomputed every Saturday morning as part of the existing weekly data
refresh (`scripts/update_saved_strategies.py`, run via
`.github/workflows/weekly-data-refresh.yml` after prices are topped up).
Only the core parameters that determine which stocks are held are saved
(see `momentum_strategy.SAVEABLE_PARAM_KEYS`) -- not cost/tax, leverage,
or display settings.

Backed by `db_public.py`, which shares the SAME Supabase project as the
private `systematic-momentum-investing-portfolio` portal (a deliberate
choice to manage one database instead of two) -- every table here is
prefixed `public_` specifically to avoid colliding with that portal's
own `saved_strategies` table, which has a different schema. This
database only ever holds non-sensitive data (strategy configs + their
computed entry/exit history); broker credentials and real trading state
stay confined to the private portal's own tables in the same database.

Since anyone can create a strategy (no login on this app), two
lightweight anti-abuse measures are built into `db_public.py`: an
`owner_key` shown once at save time (needed to delete that strategy
later) and a hard cap (`MAX_STRATEGIES = 200`) so the free-tier database
and the weekly recompute job both stay bounded.

**Setup**: needs `public_strategies_database_url` in
`.streamlit/secrets.toml` (see `.streamlit/secrets.toml.example`) for
the interactive app, and a `PUBLIC_STRATEGIES_DATABASE_URL` GitHub
Actions repo secret for the weekly job. Use Supabase's SESSION pooler
connection string (`...pooler.supabase.com:5432`), not the direct
connection host (IPv6-only -- fails on networks without IPv6, a common
home-ISP limitation) and not the Transaction pooler on port 6543
(failed in production with "SSL SYSCALL error: EOF detected" --
doesn't reliably support plain synchronous psycopg2 connections).

## Data

- `data/nifty500_list.csv` — current Nifty 500 constituents, pulled from NSE archives.
- `data/stocks/<SYMBOL>.csv` — daily OHLCV, back to **1998-01-01 where Yahoo Finance has
  it** (most current large/mid-caps do; a stock that IPO'd or was only added to Yahoo's
  coverage later just starts later — see `data/no_pre2008_data_symbols.txt`), for:
  - all 500 current Nifty 500 constituents, and
  - 470 additional symbols that were historical Nifty 500 constituents at some
    point since 1998 but have since been dropped from the index (still
    tradable, so Yahoo Finance has their data) — see "Point-in-time
    membership" below.
  Extended back from the original 2008-01-01 cutoff by `scripts/backfill_stocks_1998.py`
  (a topup-style merge -- fetches only the 1998-to-existing-earliest gap per symbol,
  not a full re-download).
- `data/index/NIFTY500.csv` — Nifty 500 index level, **1995-01-01 (the index's own base
  date) to present**. 2008+ is Yahoo's `^CRSLDX`; 1995-2007 is spliced in directly from
  NSE's own historical index API (`scripts/download_nse_benchmark_history.py`, via
  `jugaad-data`) since Yahoo's `^CRSLDX` itself only goes back to 2005-09-26 -- verified
  the two sources agree to the cent in their overlap (e.g. 2008-01-01). Open/High/Low
  for the earliest (1995-1997) NSE-sourced rows are sometimes unavailable and filled
  from Close; Volume is 0 for that whole pre-2008 stretch (NSE doesn't publish
  index-level volume).
- `data/index/NIFTY50.csv` — Nifty 50 index level (`^NSEI`), same 1995-present treatment
  as above (Yahoo only covers back to 2007-09-17 on its own), for reference.
- `data/etfs/` — daily OHLCV for 5 popular India ETFs: JUNIORBEES, BANKBEES, LIQUIDBEES, GOLDBEES (all from 2009-01-02, Yahoo's earliest available data), and MIDCAPBEES (from 2019-02-04 — Nippon renamed the underlying fund `MID150BEES`, which only launched then; there is no continuous "midcap bees" history back to 2008).
- `data/failed_symbols.txt` / `data/failed_historical_symbols.txt` — symbols yfinance couldn't fetch. Re-run the relevant download script to retry (existing files are skipped).
- `data/no_pre2008_data_symbols.txt` — symbols `backfill_stocks_1998.py` couldn't extend past their existing (2008-starting) history -- Yahoo genuinely has nothing earlier for them (later IPO, later addition to Yahoo's own coverage, etc.), not a bug.

## US & Canada universes: S&P 500 (≈ Nifty 500), NASDAQ-100 (≈ Nifty 100), Canada 500 (≈ S&P 500)

The Universe selector on the Backtest and SIP Simulator pages also offers the
two US counterparts to this app's two headline Indian universes, paired by size, plus the
Canadian broad-market equivalent of the S&P 500. The Backtest page is split into four
tabs: **Performance** (default — KPIs, equity curve, drawdown, year-wise returns),
**All trades** (the original plain trade blotter: open positions first, in current-rank
order matching the ranker's top rows, then closed newest → oldest), **Portfolio** (the
full live momentum ranker — Rank, Symbol, Company
Name, Industry, TrailingReturn/RiskAdjustedScore, Volatility, LastPrice and BUY/HOLD/SELL
zone — plus Current holdings with Rank/Zone; that section also carries the broker
connection and account controls moved over from the Broker Holdings page (connect
forms, SnapTrade account selector, Sync holdings, Disconnect — same shared sessions/
saved creds), and when a broker is connected it shows the live broker positions —
qty, avg cost, market value, P&L, weight, target membership — refreshed at most
every 60s), and **Data coverage**. **Place orders** and
**Refresh price data to latest** sit above the tabs as strategy actions; the order dialog
shows live holdings → target quantities → exact orders in one table. There is no separate
Stock Ranker page any more — its full table lives in the Portfolio tab and uses the same
sidebar filters as the backtest.

| Universe           | Matched to   | Benchmark shown        | Constituents (`data/universes/`) | Prices (`data/…`)   |
|--------------------|--------------|------------------------|----------------------------------|---------------------|
| **S&P 500**        | Nifty 500    | S&P 500 (`^GSPC`)      | `sp500.csv` (~500)               | `us_stocks/*.csv`   |
| **NASDAQ-100**     | Nifty 100    | NASDAQ-100 (`^NDX`)    | `nasdaq100.csv` (~100)           | `us_stocks/*.csv`   |
| **Canada 500**     | S&P 500      | S&P/TSX Composite (`^GSPTSE`) | `tsxcomposite.csv` (~260*) | `ca_stocks/*.csv`   |
| **US CDRs (CAD Hedged)** | —    | S&P 500 CAD Hedged (XSP.TO) | `uscdrs.csv` (~40) | `ca_stocks/*.csv`   |
| **Canada + Nifty 500** | TSX + Nifty 500 combined | TSX/Nifty 50-50 avg (`CANADANIFTY500.csv`) | `canadanifty500.csv` (760) | `merged_stocks/*.csv` (generated `IN_`/`CA_` symlinks into `stocks/` + `ca_stocks/`) |
| **Canada + Nifty Total Market** | TSX + Nifty Total Market combined | TSX/Total-Market 50-50 avg (`CANADANIFTYTOTAL.csv`, from 2005) | `canadaniftytotal.csv` (1,011) | `merged_stocks/*.csv` (same generated dir) |

**Canada + Nifty 500** and **Canada + Nifty Total Market** merge the TSX Composite with the
Nifty 500 (or the wider Nifty Total Market, ~750 names) into one ranking (top N across
both, `IN_`/`CA_`-prefixed symbols) with the same sidebar filters as every other universe
(frequency, lookbacks, ranking/volatility/sanity/52-week screens, debt screen on the
Canadian leg, exit band, stoploss/T+1). Prices stay in native Rs/CAD per column, so returns
are averaged across markets and FX moves are not modelled; the minimum-price filter
defaults to 0 (one numeric threshold across Rs/CAD is meaningless). Benchmarks are
synthetic 50/50 averages of the TSX with the Nifty 500 (from 1998) or Nifty Total Market
levels (official NSE series from Apr-2005, so that backtest starts in 2005). There is no
single-broker execution (two markets) — use the CSV order lists per market.

\* Canada has no 500-stock cap-weighted index — “Canada 500” is the S&P/TSX Composite
under its requested label: all of that index's current constituents (~220–240, in CAD via
Yahoo `.TO` tickers) **plus** the CIBC CAD-hedged CDRs on TSX (NVDA, AAPL, MSFT, … — daily
notional FX hedge via CDR-ratio adjustments; hedge spread ≤0.60%/yr plus forward-points
drag/bonus). CDR listings began Jan-2022; each CDR file's pre-listing portion is a
**synthetic reconstruction** anchored backward from its actual listing-date price
(USD returns + daily BoC−Fed forward premium − 0.60% spread; see
`scripts/build_synthetic_cdr_history.py`) so long-window backtests can include the
underlyings before the CDR existed — as-if research data, **immutable once generated**
(weekly updates only extend the actual portion), not tradable prices from that era.
The Canada 500 strategy also applies a balance-sheet screen by default: TSX names must
have **Debt/Equity < 20%** (latest-annual balance sheets in
`data/fundamentals/ca_debt_ratio.csv`, 46 of 213 names pass; metric/threshold adjustable
in the UI, CDRs exempt — see `scripts/download_ca_fundamentals.py`).
The separate **US CDRs (CAD Hedged)** universe is those ~40 CDRs alone, benchmarked to
XSP (iShares S&P 500 CAD-Hedged ETF, Yahoo history from 2002). Coverage of the rest of
the S&P 500 in CAD: BMO's newer CDR program (~40 US names under Z-prefixed tickers like
ZNVD, launched Oct-2025) mostly duplicates CIBC underlyings (plus ~13 extra: ADBE, AVGO,
COIN, LLY, LULU, MU, PLTR, SMCI, APO, NOC, VST, COP, HOOD) but Yahoo carries no prices
for Z-tickers yet, so they are excluded for now; full-index hedged exposure in one
instrument exists via hedged index ETFs (XSP/VSP/ZUE.TO) — used here as the CDR-only
benchmark — and a synthetic hedged series for all ~503 names would require modelling
the forward premium ourselves (not implemented).

Picking one of these universes switches the price directory to `data/us_stocks/` or
`data/ca_stocks/` (never mixed into `data/stocks/` -- the loaders default there, so foreign
tickers in that folder would leak into Indian backtests), switches the benchmark line to
the matched index
(`data/index/SP500.csv` / `NASDAQ100.csv` / `TSX.csv`; symmetrically, picking **Nifty 100**
now benchmarks against `data/index/NIFTY100.csv`, Yahoo `^CNX100`, history from 2005-11-30 --
every other universe keeps the Nifty 500 benchmark, as before), and prices the
minimum-price filter in the universe's currency (USD / CAD). Constituents are current
snapshots from Wikipedia
(`scripts/get_us_universes.py` -- symbols stored in Yahoo form, e.g. `BRK-B`;
`scripts/get_ca_universes.py` -- TSX tickers in Yahoo slug form, e.g. `AP-UN` for AP.UN),
and prices are daily OHLCV from 1998-01-01 via yfinance (`scripts/download_us_data.py` /
`scripts/download_ca_data.py`, bulk download with `.TO`→`.V` fallback for Canada;
`data/us_stocks/` and `data/ca_stocks/` are gitignored and ship as the `us_stocks.zip` /
`ca_stocks.zip` GitHub Release assets, exactly like `data/stocks/`/`stocks.zip`).

First-time setup on a new deployment (one-off):

```
python scripts/get_us_universes.py   # writes data/universes/{sp500,nasdaq100}.csv
python scripts/download_us_data.py   # writes data/us_stocks/*.csv + SP500/NASDAQ100 index files
python scripts/get_ca_universes.py   # writes data/universes/tsxcomposite.csv
python scripts/download_ca_data.py   # writes data/ca_stocks/*.csv + TSX index file
# ship the prices to the deployed app (same data-v1 release as stocks.zip):
(cd data/us_stocks && zip -r ../us_stocks.zip *.csv)
gh release upload data-v1 data/us_stocks.zip --clobber
(cd data/ca_stocks && zip -r ../ca_stocks.zip *.csv)
gh release upload data-v1 data/ca_stocks.zip --clobber
```

After that the weekly refresh (`scripts/refresh_weekly_data.py`, Saturday job) tops up the
US and Canadian CSVs/indices, refreshes their universe lists, rebuilds their consolidated
Parquet caches, and re-uploads `us_stocks.zip` / `ca_stocks.zip` alongside `stocks.zip`
(a failed US/CA upload warns but never blocks the Indian refresh).

**Limitations -- read before trusting US results:**

- **Survivorship bias, like every non-Nifty-500 universe:** there is no point-in-time
  membership calendar for the US/Canadian indices here (the Nifty 500 calendar is
  NSE-specific). Today's members are applied across all history back to 1998; stocks
  since removed from any of these indices are invisible (the TSX Composite also churns
  more small caps than the S&P 500, so long-history Canadian results are rougher).
- **India-only overlays are disabled for non-Indian universes** (shown greyed-out with an
  explanation): the point-in-time membership toggle, the GOLDBEES-vs-Nifty-500 regime
  filter, MTF leverage, and the India cost/tax simulation (STT/Rs capital-gains rules --
  US/Canadian results are gross of local costs and taxes).
- **Swing Trading and ETF EMA/RS Rotation don't offer US/Canadian universes/fixtures** --
  their intraday/ETF-leg datasets are NSE-specific (Upstox/Yahoo `.NS` sessions, Indian
  ETFs). The Correction Lumpsum page does include S&P 500 / NASDAQ-100 / S&P/TSX
  Composite / Nifty 100 as instruments (index levels only, no stock data needed).
- Saved Strategies work for US/Canadian universes too (the universe label is saved like
  any other; `momentum_strategy.py` applies the market's price directory/benchmark and
  forces the India-only toggles off).

## Data sanity filter (implausible pre-2008 return artifacts)

Backtesting the newly-extended 1998-2007 history surfaced 110 of ~1,089 symbols
with an implausible (>3x single-day) price jump somewhere in that window --
almost certainly unadjusted splits/mergers/symbol reuse in Yahoo's older Indian-
stock data, not real moves (e.g. `KANSAINER`, ~40x between May 2004 and June
2005). Such a stock dominates the top-N momentum ranking for however many
months its lookback window straddles the bad jump, producing a fabricated
"exceptional" period. `compute_momentum_ranking`'s new `max_trailing_return_pct`
parameter excludes a stock whose raw trailing return exceeds a threshold (the
Backtest page defaults this ON at 500%). This does NOT fully
flatten 2003/2005/2006 -- those were genuinely strong years for Indian equities
(the benchmark itself returns +98%/+36%/+34% those years) -- it only removes
individual stocks whose *reported* return is a data artifact rather than a real
market move.

## 52-week high filter

Optional, off by default: excludes a stock trading more than X% below its own
trailing 52-week high (e.g. 10% requires the current price to be at least 90%
of that high). A trend-confirmation filter -- a stock can show a strong
trailing return while having already rolled over materially from its peak;
this keeps only names making (or near) new highs. `compute_52week_high` in
`backtest_engine.py` computes this from real DAILY prices (`load_wide_daily_
field`), not the monthly/weekly resampled grid everything else here works
from, since a resample would understate the true high whenever a stock peaked
mid-period and pulled back by period-end. Adds real but modest cost to a full
backtest (~2x on local testing, ~1s extra for a ~300-period 1998-2026 run) --
needs a full daily-price lookup and rolling max at every rebalance, unlike the
other filters, which only touch the monthly/weekly grid.

## Point-in-time membership (survivorship bias fix)

The original dataset used *today's* Nifty 500 list applied backward to 2008,
which is survivorship-biased: stocks that got removed from the index
(delisted, acquired, demoted) were invisible, so the backtest only ever saw
winners. This is now fixed with a point-in-time membership calendar:

- `data/IndexInclExcl.xls` — NSE's official inclusion/exclusion log for every
  index, authoritative from 1998 to **2020-09-14**, after which NSE stopped
  updating this particular file.
- `data/membership_snapshots/*.csv` — 6 Wayback Machine snapshots of the
  constituent list (2020-07 to 2026-05), diffed pairwise to synthesize
  approximate inclusion/exclusion events and patch the 2020-2026 gap. These
  are dated at the snapshot date, so they bound *when* a change happened
  within a several-month window, not the exact day.
- `data/equity_master.csv`, `data/namechange.csv`, `data/symbolchange.csv` —
  NSE master files used to resolve historical scrip names (which change on
  renames/mergers) to current tradable ticker symbols.
- `data/nifty500_membership_calendar.csv` — the result: (symbol, start, end)
  intervals, 1,427 of them across 1,115 symbols. `end` is blank if the stock
  is still a current constituent. Built by `scripts/build_membership_calendar.py`.
  Earliest `start` across the whole calendar is **1998-08-01** -- there's no
  verified membership data for Jan-Jul 1998, so a backtest starting exactly
  1998-01-01 with point-in-time membership enforced would see 0 eligible
  stocks for those first few months. In practice this doesn't bite: any
  realistic lookback (e.g. 12 months) means the first actual rebalance
  signal isn't produced until ~13 months into the data anyway, by which
  point membership coverage has already begun.
- `data/nifty500_membership_events.csv` — the raw resolved (date, symbol,
  action) events before collapsing into intervals.
- `data/nifty500_unresolved_names.csv` — 318 historical scrip names (~25%)
  that couldn't be resolved to a live ticker. Spot-checked: these are almost
  entirely companies that were delisted, merged, or liquidated (e.g. Global
  Trust Bank, Patni Computer Systems, Jaypee Infratech) — a genuine data gap,
  not a matching bug. There is no free tradable price series for them
  anywhere.

**Net effect:** the backtest's eligible universe now averages ~424 stocks/month
(970 stocks loaded total) instead of a fixed 500, and a stock is only
ranked/held during the months it was actually a Nifty 500 member. This is
still best-effort, not a perfect reconstruction — treat absolute returns as
indicative, not precise, especially for 2020-2026 where the calendar is
snapshot-approximated rather than event-exact.

## Scripts

- `scripts/get_nifty500_list.py` — re-fetch the current constituent list.
- `scripts/download_data.py` — download/refresh the current 500 stocks + index price history.
- `scripts/get_us_universes.py` — re-fetch the current S&P 500 + NASDAQ-100 constituent lists (Wikipedia) into `data/universes/`.
- `scripts/download_us_data.py` — download/refresh S&P 500 + NASDAQ-100 stock prices (1998–present, into `data/us_stocks/`) + the SP500/NASDAQ100 index levels.
- `scripts/get_ca_universes.py` — re-fetch the current S&P/TSX Composite constituent list (Wikipedia) into `data/universes/tsxcomposite.csv` (the "Canada 500" universe).
- `scripts/download_ca_data.py` — download/refresh TSX Composite stock prices in CAD (1998–present, Yahoo `.TO` with `.V` fallback, into `data/ca_stocks/`) + the TSX index level (`^GSPTSE`).
- `scripts/build_synthetic_cdr_history.py` — prepend synthetic pre-listing hedged history to each CDR file in `data/ca_stocks/` (anchored at its listing-date price; immutable once written, fill-missing only on updates).
- `scripts/generate_order_list.py` — broker-agnostic market order-list generator (`--broker manual` offline default; `--broker kotak_neo` live preview/placement from a static-IP host); see `docs/KOTAK_NEO_PLAN.md` and the `brokers/` package (add a broker = implement `brokers/base.py`'s protocol).
- `scripts/download_etfs.py` — download/refresh the 5 India ETFs.
- `scripts/build_membership_calendar.py` — rebuild the point-in-time membership calendar (see above).
- `scripts/fetch_membership_snapshots.py` — refetch the Wayback Machine snapshot CSVs used to patch the post-2020 gap.
- `scripts/download_historical_stocks.py` — download price history for symbols found in the membership calendar that aren't in `data/stocks/` yet.
- `backtest_engine.py` — shared momentum backtest logic (used by both the CLI script and the portal).
- `scripts/momentum_backtest.py` — CLI runner using fixed parameters set at the top of the file.
- `app.py` — interactive Streamlit portal (see "Portal" above).

## Usage

```
python scripts\download_data.py               # refresh current-500 + index data
python scripts\get_us_universes.py            # refresh S&P 500 + NASDAQ-100 constituent lists
python scripts\download_us_data.py            # refresh US (S&P 500/NASDAQ-100) prices + index levels
python scripts\get_ca_universes.py            # refresh S&P/TSX Composite constituent list
python scripts\download_ca_data.py            # refresh Canada (TSX Composite) prices + index level
python scripts\download_historical_stocks.py  # refresh historical/delisted-constituent data
python scripts\momentum_backtest.py           # run with fixed CLI parameters
streamlit run app.py                          # interactive portal
```

Results are written to `data/momentum_backtest_results.csv` (monthly strategy vs. benchmark returns and cumulative curves).
