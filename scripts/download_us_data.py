"""
Download daily OHLCV history for the US universes (S&P 500 + NASDAQ-100,
see backtest_engine.US_UNIVERSES) plus the S&P 500 (SP500.csv, Yahoo ^GSPC)
and NASDAQ-100 (NASDAQ100.csv, Yahoo ^NDX) index levels, via yfinance.

Mirrors scripts/download_data.py (the Indian equivalent), with three
differences:

  - Prices go to data/us_stocks/<SYMBOL>.csv, NOT data/stocks/ -- the
    loaders default to data/stocks/, and mixing US tickers (AAPL, MSFT...)
    into that directory would leak them into Indian backtests whenever a
    universe/membership restriction is off. data/us_stocks/ is gitignored
    like data/stocks/ and ships to the deployed app the same way: zip it
    and upload as the us_stocks.zip asset of the data-v1 GitHub Release
    (see README -- ensure_us_stock_data() bootstraps from it, and the
    weekly refresh script re-uploads it every week once it exists).
  - No ".NS" suffix: US symbols are already their Yahoo tickers (the
    universe lists store them in Yahoo form, e.g. BRK-B not BRK.B -- see
    scripts/get_us_universes.py).
  - Bulk download in chunks (yf.download over ~50 tickers at a time) with a
    per-symbol retry for whatever a chunk drops -- yfinance is far faster
    this way for ~600 symbols than one HTTP round-trip each.

Start date matches the Indian stocks' backfilled history (1998-01-01) so
US backtests cover a comparable span. Existing files are skipped, so
re-running resumes after an interruption; delete a symbol's CSV (or pass
--force) to refetch it.

Survivorship bias, same caveat as download_data.py: the constituent lists
are TODAY's S&P 500 / NASDAQ-100 membership applied across all history --
stocks removed from either index are absent, and current members' data
predates their actual inclusion. There is no point-in-time membership
calendar for these universes here, so treat long-history US results the
same way as a non-Nifty-500 NSE universe backtest.
"""
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
US_STOCKS_DIR = ROOT / "data" / "us_stocks"
INDEX_DIR = ROOT / "data" / "index"
UNIVERSES_DIR = ROOT / "data" / "universes"

START = "1998-01-01"
END = None  # None = through today

INDEX_TICKERS = {
    "SP500": "^GSPC",
    "NASDAQ100": "^NDX",
}

CHUNK_SIZE = 50
MAX_RETRIES = 3
RETRY_SLEEP = 5


def download_one(ticker: str, start: str, end):
    """Single-ticker fetch with retries -- the same helper as
    download_data.py, used for indices and for retrying whatever a bulk
    chunk dropped."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            df = yf.download(
                ticker,
                start=start,
                end=end,
                progress=False,
                auto_adjust=False,
                threads=False,
            )
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                return df
            return None
        except Exception as e:
            if attempt == MAX_RETRIES:
                print(f"  FAILED {ticker}: {e}", file=sys.stderr)
                return None
            time.sleep(RETRY_SLEEP)
    return None


def _slice_ticker(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Pull one ticker's plain OHLCV frame out of a bulk yf.download result
    (MultiIndex columns -- (ticker, field) or (field, ticker) depending on
    yfinance version/group_by -- or already plain for a 1-ticker chunk)."""
    if not isinstance(df.columns, pd.MultiIndex):
        return df
    for level in (0, 1):
        if ticker in df.columns.get_level_values(level):
            sub = df.xs(ticker, axis=1, level=level)
            if isinstance(sub.columns, pd.MultiIndex):
                sub.columns = sub.columns.get_level_values(0)
            return sub
    return pd.DataFrame()


def _usable(df: pd.DataFrame) -> bool:
    """True if a sliced frame actually has prices. A ticker Yahoo's bulk
    endpoint timed out on comes back as a full-length all-NaN frame (rows
    present, Close entirely NaN) -- `df.empty` is False for that, so without
    this check it would be saved as-is and the solo retry below never runs
    (found in practice: CCL/CPRT/DHR/CTSH/CPAY in the first full download)."""
    return df is not None and not df.empty and "Close" in df.columns and df["Close"].notna().any()


def download_index():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    for name, ticker in INDEX_TICKERS.items():
        print(f"Downloading index {name} ({ticker})...")
        df = download_one(ticker, START, END)
        if df is None:
            print(f"  Could not download {name}")
            continue
        out = INDEX_DIR / f"{name}.csv"
        df.to_csv(out)
        print(f"  Saved {len(df)} rows to {out}")


def us_universe_symbols() -> list[str]:
    """Union of the S&P 500 and NASDAQ-100 constituent symbols (the same
    symbols are used by both universes -- a stock in both needs one file)."""
    symbols: set[str] = set()
    for key in ("sp500", "nasdaq100"):
        f = UNIVERSES_DIR / f"{key}.csv"
        if not f.exists():
            raise RuntimeError(
                f"{f} not found -- run `python scripts/get_us_universes.py` first "
                "to fetch the current constituent lists from Wikipedia."
            )
        symbols |= set(pd.read_csv(f)["Symbol"].astype(str).str.strip())
    return sorted(symbols)


def download_stocks(force: bool = False):
    US_STOCKS_DIR.mkdir(parents=True, exist_ok=True)
    symbols = us_universe_symbols()
    todo = [s for s in symbols if force or not (US_STOCKS_DIR / f"{s}.csv").exists()]
    print(f"{len(symbols)} US symbols across S&P 500 + NASDAQ-100; "
          f"{len(todo)} to download ({len(symbols) - len(todo)} already present).")

    failed = []
    for start in tqdm(range(0, len(todo), CHUNK_SIZE), desc="Downloading US stocks (bulk chunks)"):
        chunk = todo[start:start + CHUNK_SIZE]
        try:
            bulk = yf.download(
                chunk, start=START, end=END,
                progress=False, auto_adjust=False, threads=True,
            )
        except Exception as e:
            print(f"  Chunk starting {chunk[0]} failed wholesale ({e}) -- retrying per-symbol.",
                  file=sys.stderr)
            bulk = None
        for sym in chunk:
            df = _slice_ticker(bulk, sym) if bulk is not None else pd.DataFrame()
            if not _usable(df):
                df = download_one(sym, START, END)  # bulk chunk dropped it -- retry solo
            if not _usable(df):
                failed.append(sym)
                continue
            df.to_csv(US_STOCKS_DIR / f"{sym}.csv")
        time.sleep(0.3)  # be polite to Yahoo's endpoint, bulk or not

    print(f"\nDone. {len(todo) - len(failed)} newly downloaded, {len(failed)} failed.")
    if failed:
        failed_path = ROOT / "data" / "failed_us_symbols.txt"
        failed_path.write_text("\n".join(failed))
        print(f"Failed symbols written to {failed_path}")
        print("Retry failures by re-running this script (existing files are skipped).")


def main(argv=None):
    force = "--force" in (argv if argv is not None else sys.argv[1:])
    download_index()
    download_stocks(force=force)
    print(
        "\nNOTE: these lists reflect CURRENT S&P 500 / NASDAQ-100 membership "
        "applied across all history since 1998 -- survivorship bias included "
        "(same caveat as every non-Nifty-500 universe in this app). To ship "
        "this data to the deployed app, zip data/us_stocks/ and upload it as "
        "us_stocks.zip on the data-v1 GitHub Release (see README)."
    )


if __name__ == "__main__":
    main()
