"""
Fetch the CURRENT constituent list for the two US universes this app offers
(see backtest_engine.US_UNIVERSES):

  - S&P 500    -- the US broad-~500 match for the Nifty 500
  - NASDAQ-100 -- the US large-100 match for the Nifty 100

Source: Wikipedia's constituent tables ("List of S&P 500 companies" and the
dedicated "List of NASDAQ-100 companies" page -- the main NASDAQ-100 article
no longer carries a components table). Free, no API key, and the same kind
of current-snapshot list get_nse_universes.py saves for the NSE indices:
these are CURRENT constituents applied across all history in a backtest,
not a point-in-time membership calendar (none is built for the US indices
here -- see README for the survivorship-bias caveat this shares with every
non-Nifty-500 universe).

Saves data/universes/sp500.csv and data/universes/nasdaq100.csv with a
Symbol column (plus Company Name / Sector where Wikipedia gives them --
load_universe_symbols only reads Symbol; the ranking section uses the rest
for display). Symbols are stored in YAHOO form: Wikipedia writes Berkshire
Hathaway class B as "BRK.B", Yahoo Finance as "BRK-B" -- the '.' -> '-'
normalisation below makes data/universes/*.csv symbols match
data/us_stocks/ filenames and yfinance tickers exactly.

Requires an HTML table parser for pandas.read_html (lxml -- in
requirements.txt so the weekly refresh job installs it too).
"""
from __future__ import annotations

import sys
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "universes"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# key -> (wikipedia URL, symbol column name, company column name, sector column name)
SOURCES: dict[str, tuple[str, str, str, str | None]] = {
    "sp500": (
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        "Symbol", "Security", "GICS Sector",
    ),
    "nasdaq100": (
        "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies",
        "Ticker", "Company", "ICB Industry",
    ),
}


def fetch_table(url: str, symbol_col: str) -> pd.DataFrame:
    """First table on the page with a `symbol_col` column and >50 rows (the
    constituents table -- both pages carry smaller infobox/navbox tables
    read_html happily returns first if you just take tables[0] blindly...
    actually tables[0] IS the constituents table on both pages today, but
    matching on the column name keeps this robust to page reshuffles)."""
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    for table in pd.read_html(StringIO(resp.text)):
        cols = [str(c).strip() for c in table.columns]
        if symbol_col in cols and len(table) > 50:
            table.columns = cols
            return table
    raise RuntimeError(f"No constituents table with a '{symbol_col}' column found at {url}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for key, (url, symbol_col, company_col, sector_col) in SOURCES.items():
        df = fetch_table(url, symbol_col)

        out = pd.DataFrame()
        # Yahoo form: BRK.B -> BRK-B, BF.B -> BF-B (see docstring above).
        out["Symbol"] = (
            df[symbol_col].astype(str).str.strip().str.replace(".", "-", regex=False)
        )
        out = out[out["Symbol"].notna() & (out["Symbol"] != "")].drop_duplicates("Symbol")
        if company_col in df.columns:
            out["Company Name"] = df.loc[out.index, company_col].astype(str).str.strip()
        # startswith, not equality: Wikipedia headers carry footnote markers
        # (the NASDAQ-100 table's "ICB Industry[2]").
        sector_actual = next(
            (c for c in df.columns if sector_col is not None and str(c).startswith(sector_col)),
            None,
        )
        if sector_actual is not None:
            out["Sector"] = df.loc[out.index, sector_actual].astype(str).str.strip()
        out = out.sort_values("Symbol").reset_index(drop=True)

        expected_min = 400 if key == "sp500" else 80
        if len(out) < expected_min:
            print(
                f"Warning: {key} only yielded {len(out)} symbols (expected ~"
                f"{'500' if key == 'sp500' else '100'}) -- Wikipedia table shape may "
                "have changed; check before trusting this list.",
                file=sys.stderr,
            )
        path = OUT_DIR / f"{key}.csv"
        out.to_csv(path, index=False)
        print(f"{key}: {len(out)} symbols -> {path}")


if __name__ == "__main__":
    main()
