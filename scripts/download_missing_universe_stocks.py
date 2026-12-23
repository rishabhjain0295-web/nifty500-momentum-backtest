"""
Download price history for symbols that appear in one of the NSE universe
lists (data/universes/*.csv, see get_nse_universes.py) but aren't already in
data/stocks/ -- mostly smaller/more recently listed names pulled in by
Nifty Microcap 250 / Nifty Total Market that weren't part of the original
bulk download. Same download logic as download_historical_stocks.py.
"""
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
STOCKS_DIR = ROOT / "data" / "stocks"
UNIVERSES_DIR = ROOT / "data" / "universes"

START = "2008-01-01"
END = None
MAX_RETRIES = 3
RETRY_SLEEP = 5


def download_one(symbol: str):
    """Download from whichever of .NS/.BO carries the LONGER history
    (some names listed on BSE years before NSE -- e.g. TIMEX: .BO from
    2002 vs .NS only from its Apr-2026 NSE listing -- and the ranking
    needs a price at the lookback-window start, so the deeper series
    is the right source)."""
    best = None
    for attempt in range(1, MAX_RETRIES + 1):
        best = None
        for suffix in (".NS", ".BO"):
            try:
                df = yf.download(f"{symbol}{suffix}", start=START, end=END,
                                 progress=False, auto_adjust=False, threads=False)
            except Exception as e:
                if attempt == MAX_RETRIES:
                    print(f"  FAILED {symbol}{suffix}: {e}", file=sys.stderr)
                continue
            if df is None or df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if best is None or len(df) > len(best):
                best = df
        if best is not None:
            return best
        time.sleep(RETRY_SLEEP)
    return None


def main():
    all_universe_symbols: set[str] = set()
    # NSE lists only (nifty*.csv): the CA/US/merging lists in this dir use
    # bare or IN_/CA_-prefixed symbols that are not NSE tickers.
    for f in UNIVERSES_DIR.glob("nifty*.csv"):
        all_universe_symbols |= set(
            pd.read_csv(f, dtype={"Symbol": str}, keep_default_na=False)["Symbol"]
            .str.strip().str.upper())

    have = {f.stem for f in STOCKS_DIR.glob("*.csv")}
    need = sorted(all_universe_symbols - have)
    print(f"{len(need)} symbols to attempt (from {len(all_universe_symbols)} across all universes, {len(have)} already downloaded)")

    failed = []
    for sym in tqdm(need, desc="Downloading missing universe symbols"):
        out = STOCKS_DIR / f"{sym}.csv"
        if out.exists():
            continue
        df = download_one(sym)
        if df is None or df.empty:
            failed.append(sym)
            continue
        df.to_csv(out)
        time.sleep(0.3)

    print(f"\nDone. {len(need) - len(failed)} newly downloaded, {len(failed)} failed.")
    if failed:
        print("Failed:", failed)


if __name__ == "__main__":
    main()
