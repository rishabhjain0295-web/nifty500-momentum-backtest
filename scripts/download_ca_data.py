"""
Download daily OHLCV history for the Canadian universe ("Canada 500" =
S&P/TSX Composite constituents, see backtest_engine.CA_UNIVERSES) plus the
S&P/TSX Composite index level itself (data/index/TSX.csv, Yahoo ^GSPTSE),
via yfinance.

Mirrors scripts/download_us_data.py, with Canadian specifics:

  - Prices go to data/ca_stocks/<SYMBOL>.csv (bare TSX symbol, Yahoo slug
    form -- AP-UN not AP.UN; see get_ca_universes.py), NEVER data/stocks/
    or data/us_stocks/ -- the loaders default per-market, and mixing CAD
    TSX listings into another market's directory would corrupt its
    backtests. data/ca_stocks/ is gitignored and ships the same way as
    the US data: zip + upload as the ca_stocks.zip asset of the data-v1
    GitHub Release (ensure_ca_stock_data() bootstraps from it; the weekly
    refresh re-uploads it).
  - Yahoo tickers carry the exchange suffix: primary ".TO" (TSX), fallback
    ".V" (TSX Venture) for anything .TO has no data for. The bare-symbol
    US listing is deliberately NOT a fallback -- a same-ticker US listing
    would silently substitute a USD price series for the CAD TSX one.
  - Prices are in CAD (Yahoo .TO/.V quote in CAD).

Start date matches the US/Indian histories (1998-01-01). Existing files
are skipped, so re-running resumes; --force refetches everything. Note:
CDR tickers' files may have a SYNTHETIC pre-listing portion prepended by
scripts/build_synthetic_cdr_history.py (anchored hedged reconstruction
from the US underlying, immutable once written) -- skip-existing and the
weekly top-up's overwrite-overlap merge preserve it (fresh actual rows
only replace dates from the listing onward). Bulk
download in chunks with a per-symbol/per-candidate retry (including the
all-NaN-frame guard from download_us_data.py -- a bulk timeout otherwise
saves as a "successful" empty file).

Survivorship bias, same caveat as the US script: TODAY's TSX Composite
membership applied across all history. Canada's index also churns more
small-cap names in/out than the S&P 500, so long-history results here are
indicative, not precise.
"""
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
CA_STOCKS_DIR = ROOT / "data" / "ca_stocks"
INDEX_DIR = ROOT / "data" / "index"
UNIVERSES_DIR = ROOT / "data" / "universes"

START = "1998-01-01"
END = None  # None = through today

INDEX_TICKERS = {
    "TSX": "^GSPTSE",
    # Benchmark for the CDR-only universe: iShares S&P 500 CAD-Hedged ETF
    # (tracks the S&P 500 Hedged to CAD index; Yahoo history from 2002).
    # An investable hedged benchmark, same rationale as GOLDBEES for gold.
    "SP500H": "XSP.TO",
}

CHUNK_SIZE = 50
MAX_RETRIES = 3
RETRY_SLEEP = 5


def download_one(ticker: str, start: str, end):
    """Single-ticker fetch with retries (same helper as download_us_data.py)."""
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
    (MultiIndex columns -- either level may hold the ticker depending on
    yfinance version/group_by -- or already plain for a 1-ticker chunk)."""
    if df is None or not isinstance(df.columns, pd.MultiIndex):
        return df if df is not None else pd.DataFrame()
    for level in (0, 1):
        if ticker in df.columns.get_level_values(level):
            sub = df.xs(ticker, axis=1, level=level)
            if isinstance(sub.columns, pd.MultiIndex):
                sub.columns = sub.columns.get_level_values(0)
            return sub
    return pd.DataFrame()


def _usable(df: pd.DataFrame) -> bool:
    """True if a frame actually has prices (a bulk-endpoint timeout returns
    a full-length all-NaN frame -- non-empty, so `df.empty` alone misses it;
    see download_us_data.py)."""
    return df is not None and not df.empty and "Close" in df.columns and df["Close"].notna().any()


def candidates_for(symbol: str) -> list[str]:
    """Yahoo tickers to try for a bare TSX symbol, best first: TSX (.TO),
    then TSX Venture (.V). No bare-ticker fallback (see docstring)."""
    return [f"{symbol}.TO", f"{symbol}.V"]


def download_index():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    for name, ticker in INDEX_TICKERS.items():
        print(f"Downloading index {name} ({ticker})...")
        df = download_one(ticker, START, END)
        if df is None or not _usable(df):
            print(f"  Could not download {name}")
            continue
        out = INDEX_DIR / f"{name}.csv"
        df.to_csv(out)
        print(f"  Saved {len(df)} rows to {out}")


def ca_universe_symbols() -> list[str]:
    """Union of the Canada 500 (TSX Composite + CDRs) and US CDRs-only
    universe files -- the same underlying .TO files serve both."""
    symbols: set[str] = set()
    for fname in ("tsxcomposite.csv", "uscdrs.csv"):
        f = UNIVERSES_DIR / fname
        if not f.exists():
            raise RuntimeError(
                f"{f} not found -- run `python scripts/get_ca_universes.py` first "
                "to fetch the current S&P/TSX Composite constituents from Wikipedia."
            )
        # keep_default_na=False: "NA" (National Bank) is a real ticker, not NaN.
        symbols |= {
            s.strip() for s in pd.read_csv(f, dtype={"Symbol": str}, keep_default_na=False)["Symbol"].astype(str)
            if s.strip() and s.strip().lower() != "nan"
        }
    return sorted(symbols)


def download_stocks(force: bool = False):
    CA_STOCKS_DIR.mkdir(parents=True, exist_ok=True)
    symbols = ca_universe_symbols()
    todo = [s for s in symbols if force or not (CA_STOCKS_DIR / f"{s}.csv").exists()]
    print(f"{len(symbols)} TSX Composite symbols; {len(todo)} to download "
          f"({len(symbols) - len(todo)} already present).")

    failed = []
    for start in tqdm(range(0, len(todo), CHUNK_SIZE), desc="Downloading CA stocks (bulk chunks)"):
        chunk = todo[start:start + CHUNK_SIZE]
        primary = [candidates_for(s)[0] for s in chunk]
        try:
            bulk = yf.download(
                primary, start=START, end=END,
                progress=False, auto_adjust=False, threads=True,
            )
        except Exception as e:
            print(f"  Chunk starting {chunk[0]} failed wholesale ({e}) -- retrying per-symbol.",
                  file=sys.stderr)
            bulk = None
        for sym in chunk:
            df = _slice_ticker(bulk, candidates_for(sym)[0]) if bulk is not None else pd.DataFrame()
            if not _usable(df):
                # Solo retry on the primary ticker, then the .V fallback.
                for ticker in candidates_for(sym):
                    df = download_one(ticker, START, END)
                    if _usable(df):
                        break
            if not _usable(df):
                failed.append(sym)
                continue
            df.to_csv(CA_STOCKS_DIR / f"{sym}.csv")
        time.sleep(0.3)  # be polite to Yahoo's endpoint, bulk or not

    print(f"\nDone. {len(todo) - len(failed)} newly downloaded, {len(failed)} failed.")
    if failed:
        failed_path = ROOT / "data" / "failed_ca_symbols.txt"
        failed_path.write_text("\n".join(failed))
        print(f"Failed symbols written to {failed_path}")
        print("Retry failures by re-running this script (existing files are skipped).")


def main(argv=None):
    force = "--force" in (argv if argv is not None else sys.argv[1:])
    download_index()
    download_stocks(force=force)
    print(
        "\nNOTE: this list reflects CURRENT S&P/TSX Composite membership "
        "applied across all history since 1998 -- survivorship bias included "
        "(same caveat as every non-Nifty-500 universe in this app). To ship "
        "this data to the deployed app, zip data/ca_stocks/ and upload it as "
        "ca_stocks.zip on the data-v1 GitHub Release (see README)."
    )


if __name__ == "__main__":
    main()
