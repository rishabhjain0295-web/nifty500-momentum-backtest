"""
Fetch the CURRENT constituent list for the Canadian universe this app offers
(see backtest_engine.CA_UNIVERSES): "Canada 500", the broad-market match for
the S&P 500. Canada has no 500-stock cap-weighted index -- the underlying
index is the S&P/TSX Composite, with only ~220-240 constituents -- so this
list is ALL of the S&P/TSX Composite's current members, not padded to 500
with illiquid TSX Venture names that have no usable price history here.

Source: the constituents table on Wikipedia's "S&P/TSX Composite Index"
article (Ticker / Company / Sector / Industry), PLUS the CIBC Canadian
Depositary Receipts (CAD Hedged) directory (cdr.cibc.com): TSX-traded CDRs
on popular US megacaps (NVDA, AAPL, MSFT, ... -- ticker NVDA on TSX, listed
Jan-2022) whose CAD price embeds a daily notional FX hedge, so their CAD
returns track the underlying USD stock returns (minus CIBC's hedge spread,
avg <=0.60%/yr, and the CAD/US forward-points drag/bonus). Including them
lets a Canadian-resident backtest hold US winners in hedged-CAD terms
alongside domestic TSX names. CDR listings only began in 2021-2022, so
they are simply ineligible (no price history) in earlier years -- the
engine's price-availability check handles that, no special-casing needed.
Free, no API key, and the same current-snapshot semantics as
get_us_universes.py / get_nse_universes.py: today's members applied across
all history in a backtest, no point-in-time membership calendar.

Saves data/universes/tsxcomposite.csv with a Symbol column (plus Company
Name / Sector where Wikipedia gives them). Symbols are stored in YAHOO form:
TSX class/unit tickers use a dot (AP.UN, BBD.B, ACO.X) but Yahoo Finance
writes them with a dash (AP-UN.TO, BBD-B.TO) -- replacing '.' with '-' here
makes universe symbols match data/ca_stocks/ filenames exactly, and the
download ticker is simply f"{symbol}.TO" (see download_ca_data.py).

Requires an HTML table parser for pandas.read_html (lxml -- already in
requirements.txt for get_us_universes.py).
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

URL = "https://en.wikipedia.org/wiki/S%26P/TSX_Composite_Index"

# CIBC CDR (CAD Hedged) tickers on TSX, from the CDR directory at
# cdr.cibc.com (checked 2026-12-10; the directory page is JS-driven, so
# this curated list -- cross-verified against Yahoo .TO availability at
# adoption time -- is the reproducible source; refresh it from the
# directory when CIBC adds/removes series). BAC/KO had no Yahoo .TO data
# at check time and land on download_ca_data.py's failed list until/unless
# Yahoo covers them; they stay in the universe file for completeness.
CDR_TICKERS = [
    "AAPL", "ABBV", "AMD", "AMZN", "BA", "BAC", "BRK", "COST", "CRM", "CSCO",
    "CVS", "CVX", "DIS", "GOOG", "GS", "HD", "HON", "IBM", "INTC", "JPM",
    "KO", "MA", "MCD", "META", "MSFT", "NFLX", "NKE", "NVDA", "PFE", "PG",
    "PYPL", "SBUX", "TSLA", "UBER", "UNH", "UPS", "VISA", "VZ", "WMT", "XOM",
]


def fetch_table(url: str) -> pd.DataFrame:
    """The constituents table: has a Ticker column and >50 rows (the page
    also carries smaller historical-performance tables read_html returns --
    matching on the column name keeps this robust to page reshuffles)."""
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    # keep_default_na=False is ESSENTIAL here: "NA" is National Bank of
    # Canada's real TSX ticker, and pandas' default NA values would parse
    # it as a missing value (found in practice -- it silently became a
    # literal "nan" symbol in the first version of this list).
    for table in pd.read_html(StringIO(resp.text), keep_default_na=False):
        cols = [str(c).strip() for c in table.columns]
        if "Ticker" in cols and len(table) > 50:
            table.columns = cols
            return table
    raise RuntimeError(f"No constituents table with a 'Ticker' column found at {url}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = fetch_table(URL)

    out = pd.DataFrame()
    # Yahoo form: AP.UN -> AP-UN, BBD.B -> BBD-B (see docstring above).
    out["Symbol"] = (
        df["Ticker"].astype(str).str.strip().str.replace(".", "-", regex=False)
    )
    out = out[
        out["Symbol"].notna()
        & (out["Symbol"].str.strip() != "")
        & (out["Symbol"].str.strip().str.lower() != "nan")
    ].drop_duplicates("Symbol")
    if "Company" in df.columns:
        out["Company Name"] = df.loc[out.index, "Company"].astype(str).str.strip()
    # startswith, not equality: headers carry footnote markers ("Sector [10]").
    sector_col = next((c for c in df.columns if str(c).startswith("Sector")), None)
    if sector_col is not None:
        out["Sector"] = df.loc[out.index, sector_col].astype(str).str.strip()
    # Merge in the CAD-hedged CDRs (see CDR_TICKERS above). Company/sector
    # cross-filled from the S&P 500 universe file (data/universes/sp500.csv,
    # written by get_us_universes.py -- every CDR underlying is an S&P 500
    # member; BRK maps to BRK-B there). A CDR ticker that collides with a
    # TSX Composite symbol is skipped (the TSX row wins -- same .TO file).
    sp500_path = OUT_DIR / "sp500.csv"
    sp_lookup = {}
    if sp500_path.exists():
        sp = pd.read_csv(sp500_path, dtype={"Symbol": str}, keep_default_na=False)
        for _, r in sp.iterrows():
            sp_lookup[r["Symbol"]] = r
    have = set(out["Symbol"])
    all_cdr_rows = []
    for tick in CDR_TICKERS:
        src = sp_lookup.get("BRK-B" if tick == "BRK" else tick)
        all_cdr_rows.append({
            "Symbol": tick,
            "Company Name": (src["Company Name"] if src is not None and "Company Name" in sp.columns else f"{tick} (CDR)"),
            "Sector": (src["Sector"] if src is not None and "Sector" in sp.columns else ""),
        })
    cdr_rows = [r for r in all_cdr_rows if r["Symbol"] not in have]
    if cdr_rows:
        out = pd.concat([out, pd.DataFrame(cdr_rows)], ignore_index=True)
        print(f"  merged {len(cdr_rows)} CDR (CAD Hedged) tickers: {sorted(r['Symbol'] for r in cdr_rows)[:8]}...")
    # Also write the CDR-only universe file (the "US CDRs (CAD Hedged)"
    # selector pool -- same 40 tickers, no TSX names). BMO's newer CDR
    # program (Z-prefixed tickers like ZNVD, Oct-2025) is NOT included:
    # Yahoo carries no .TO prices for those tickers yet, and they largely
    # duplicate CIBC underlyings anyway (plus ~13 names CIBC doesn't
    # offer -- ADBE/AVGO/COIN/LLY/LULU/MU/PLTR/SMCI/APO/NOC/VST/COP/HOOD --
    # revisit if/when Yahoo covers Z-tickers).
    uscdrs_path = OUT_DIR / "uscdrs.csv"
    pd.DataFrame(all_cdr_rows).sort_values("Symbol").to_csv(uscdrs_path, index=False)
    print(f"uscdrs: {len(all_cdr_rows)} symbols -> {uscdrs_path}")
    out = out.sort_values("Symbol").reset_index(drop=True)

    if len(out) < 150:
        print(
            f"Warning: only {len(out)} symbols fetched (expected ~260 = TSX "
            "Composite ~220 + CDRs ~40) -- Wikipedia table shape may have "
            "changed; check before trusting this list.",
            file=sys.stderr,
        )
    path = OUT_DIR / "tsxcomposite.csv"
    out.to_csv(path, index=False)
    print(f"tsxcomposite: {len(out)} symbols -> {path}")


if __name__ == "__main__":
    main()
