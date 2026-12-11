"""
Download latest balance-sheet debt ratios for the TSX Composite names in
data/universes/tsxcomposite.csv (the primary-listing part of the Canada 500
universe), via Yahoo Finance (.TO tickers), to
data/fundamentals/ca_debt_ratio.csv.

Why: the Canada 500 strategy applies a balance-sheet quality screen --
debt ratio < 20% by default (see app.py's filter). Yahoo's Ticker.info is
incomplete for many .TO names (debtToEquity often None for banks), but
Ticker.balance_sheet reliably exposes the raw components, so we store
those and compute every common definition from them:

  DebtAssetsPct   = Total Debt / Total Assets * 100        ("debt ratio")
  DebtEquityPct   = Total Debt / Stockholders Equity * 100
  LiabAssetsPct   = Total Liabilities / Total Assets * 100

Definitions differ wildly for banks/utilities (RY: Debt/Assets ~24% but
Liabilities/Assets ~94%), so the strategy UI lets the user pick the
metric; the 20% default threshold applies to whichever is selected.

Snapshot, not point-in-time (same simplification as the universe lists):
the LATEST annual balance sheet applied across all history. CDR tickers
are excluded here (their balances are the US parents'); the strategy
treats missing ratios as exempt (fail-open), documented in app.py.

Run weekly by refresh_weekly_data.py (best-effort); also runnable
standalone. Output is small and committed to git.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "fundamentals" / "ca_debt_ratio.csv"
UNIVERSE_PATH = ROOT / "data" / "universes" / "tsxcomposite.csv"
sys.path.insert(0, str(ROOT / "scripts"))
from get_ca_universes import CDR_TICKERS  # noqa: E402

FIELDS = {
    "Total Debt": "TotalDebt",
    "Total Liabilities Net Minority Interest": "TotalLiabilities",
    "Total Assets": "TotalAssets",
    "Stockholders Equity": "Equity",
}


def fetch_one(symbol: str) -> dict | None:
    for attempt in range(3):
        try:
            bs = yf.Ticker(f"{symbol}.TO").balance_sheet
            if bs is None or bs.empty:
                return None
            latest = bs.iloc[:, 0]
            row = {"Symbol": symbol, "AsOf": str(bs.columns[0].date())}
            for src, dst in FIELDS.items():
                row[dst] = float(latest.loc[src]) if src in latest.index and pd.notna(latest.loc[src]) else None
            return row
        except Exception as e:
            if attempt == 2:
                print(f"  FAILED {symbol}: {e}", file=sys.stderr)
                return None
            time.sleep(5)
    return None


def main() -> None:
    if not UNIVERSE_PATH.exists():
        raise RuntimeError(f"{UNIVERSE_PATH} not found -- run scripts/get_ca_universes.py first.")
    # keep_default_na=False: "NA" (National Bank) is a real ticker.
    syms = pd.read_csv(UNIVERSE_PATH, dtype={"Symbol": str}, keep_default_na=False)["Symbol"].astype(str).str.strip()
    # Primary TSX listings only (exclude CDR tickers -- US parents).
    syms = sorted({s for s in syms if s and s.lower() != "nan" and s not in set(CDR_TICKERS)})
    print(f"Fetching balance sheets for {len(syms)} TSX symbols...")
    rows = []
    for i, sym in enumerate(syms, 1):
        r = fetch_one(sym)
        if r:
            rows.append(r)
        if i % 50 == 0:
            print(f"  {i}/{len(syms)}")
        time.sleep(0.2)
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("no balance-sheet data fetched -- Yahoo may be unreachable; kept existing file untouched")
    df["DebtAssetsPct"] = df["TotalDebt"] / df["TotalAssets"] * 100
    df["DebtEquityPct"] = df["TotalDebt"] / df["Equity"] * 100
    df["LiabAssetsPct"] = df["TotalLiabilities"] / df["TotalAssets"] * 100
    df = df[["Symbol", "AsOf", "DebtAssetsPct", "DebtEquityPct", "LiabAssetsPct",
             "TotalDebt", "TotalLiabilities", "TotalAssets", "Equity"]].sort_values("Symbol")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    for col in ["DebtAssetsPct", "DebtEquityPct", "LiabAssetsPct"]:
        print(f"{col}: {df[col].notna().sum()} with data, <20%: {(df[col] < 20).sum()}")
    print(f"Saved {len(df)} rows -> {OUT_PATH}")


if __name__ == "__main__":
    main()
