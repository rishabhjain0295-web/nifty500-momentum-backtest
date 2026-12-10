"""
Download hourly (60m) OHLCV history for the US and Canadian universes, for
the Swing Trading page's hourly strategies (EMA crossover / ORB / RSI
hourly / 2-hourly pairing).

Mirror of scripts/download_hourly_data.py (the Indian version), which
downloads Yahoo hourly bars (~2-3 year window -- a hard Yahoo limit for
60m, not a choice) for a momentum-selected subset. For the US/Canada we
simply download EVERY universe symbol (S&P 500 + NASDAQ-100 from
data/universes/{sp500,nasdaq100}.csv into data/us_hourly/, TSX Composite
+ CDRs from {tsxcomposite,uscdrs}.csv into data/ca_hourly/ as bare symbols
fetched as "<SYM>.TO") -- ~520 + ~260 files, bulk-chunked like
download_us_data.py, skip-existing so re-runs resume.

Hourly Yahoo frames have no Adj Close (loaders only need Open/High/Low/
Close) and tz-aware timestamps (America/Toronto / America/New_York);
backtest_engine.load_hourly_* already converts tz-aware indexes to naive
wall-clock, matching the daily loaders' convention. 2-hourly bars pair
consecutive hourly bars within each trading day (generic -- works for
US/CA sessions too, not just NSE's 9:15 start).

data/us_hourly/ and data/ca_hourly/ are gitignored and ship as
us_hourly.zip / ca_hourly.zip Release assets, same bootstrap pattern as
the daily data (ensure_us_hourly_data / ensure_ca_hourly_data).
"""
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
UNIVERSES_DIR = ROOT / "data" / "universes"

MARKETS = {
    # out dir name -> (universe files, ticker formatter, failed-list name)
    "us_hourly": (["sp500.csv", "nasdaq100.csv"], lambda s: s, "failed_us_hourly_symbols.txt"),
    "ca_hourly": (["tsxcomposite.csv", "uscdrs.csv"], lambda s: f"{s}.TO", "failed_ca_hourly_symbols.txt"),
}

PERIOD = "730d"  # Yahoo's max trailing window for 60m bars
CHUNK_SIZE = 25
MAX_RETRIES = 3
RETRY_SLEEP = 5


def download_one(ticker: str):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            df = yf.download(
                ticker, period=PERIOD, interval="60m",
                progress=False, auto_adjust=False, threads=False,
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


def _slice_ticker(df, ticker):
    if df is None or not isinstance(df.columns, pd.MultiIndex):
        return df if df is not None else pd.DataFrame()
    for level in (0, 1):
        if ticker in df.columns.get_level_values(level):
            sub = df.xs(ticker, axis=1, level=level)
            if isinstance(sub.columns, pd.MultiIndex):
                sub.columns = sub.columns.get_level_values(0)
            return sub
    return pd.DataFrame()


def _usable(df) -> bool:
    return df is not None and not df.empty and "Close" in df.columns and df["Close"].notna().any()


def symbols_for(files) -> list[str]:
    out: set[str] = set()
    for fname in files:
        f = UNIVERSES_DIR / fname
        if not f.exists():
            raise RuntimeError(f"{f} not found -- run the get_*_universes script first.")
        out |= {
            s.strip() for s in pd.read_csv(f, dtype={"Symbol": str}, keep_default_na=False)["Symbol"].astype(str)
            if s.strip() and s.strip().lower() != "nan"
        }
    return sorted(out)


def download_market(out_dir_name: str, files, fmt, failed_name: str):
    out_dir = ROOT / "data" / out_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)
    symbols = symbols_for(files)
    todo = [s for s in symbols if not (out_dir / f"{s}.csv").exists()]
    print(f"\n{out_dir_name}: {len(symbols)} symbols, {len(todo)} to download "
          f"({len(symbols) - len(todo)} already present).")
    failed = []
    for start in tqdm(range(0, len(todo), CHUNK_SIZE), desc=f"Downloading {out_dir_name}"):
        chunk = todo[start:start + CHUNK_SIZE]
        tickers = [fmt(s) for s in chunk]
        try:
            bulk = yf.download(tickers, period=PERIOD, interval="60m",
                               progress=False, auto_adjust=False, threads=True)
        except Exception as e:
            print(f"  Chunk starting {chunk[0]} failed wholesale ({e}) -- retrying per-symbol.",
                  file=sys.stderr)
            bulk = None
        for sym, tk in zip(chunk, tickers):
            df = _slice_ticker(bulk, tk) if bulk is not None else pd.DataFrame()
            if not _usable(df):
                df = download_one(tk)
            if not _usable(df):
                failed.append(sym)
                continue
            df.to_csv(out_dir / f"{sym}.csv")
        time.sleep(0.3)
    print(f"Done {out_dir_name}: {len(todo) - len(failed)} downloaded, {len(failed)} failed.")
    if failed:
        (ROOT / "data" / failed_name).write_text("\n".join(failed))
        print(f"Failed written to data/{failed_name}: {failed[:15]}")


def main():
    for out_dir_name, (files, fmt, failed_name) in MARKETS.items():
        download_market(out_dir_name, files, fmt, failed_name)


if __name__ == "__main__":
    main()
