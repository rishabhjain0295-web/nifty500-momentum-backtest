"""
Download latest balance-sheet debt ratios for the Nifty Total Market
names in data/universes/niftytotalmarket.csv (the widest Indian list --
it covers the Nifty 500 constituents too), via Yahoo Finance (.NS
tickers, .BO fallback), to data/fundamentals/in_debt_ratio.csv.

Mirror of scripts/download_ca_fundamentals.py for Indian names: same
raw components, same three computed definitions, so the app's
debt-ratio screen applies the identical metric/threshold logic in
India (and on the IN leg of the combined universes). Definitions
differ wildly for banks/utilities -- the UI lets the user pick the
metric deliberately. Names Yahoo has no balance sheet for are absent
from the file and exempt (fail-open) in the strategy.

Snapshot, not point-in-time (same simplification as the universe
lists): the LATEST annual balance sheet applied across all history.

Run weekly by refresh_weekly_data.py (best-effort); also runnable
standalone. Output is small and committed to git.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "fundamentals" / "in_debt_ratio.csv"
UNIVERSE_PATH = ROOT / "data" / "universes" / "niftytotalmarket.csv"

FIELDS = {
    "Total Debt": "TotalDebt",
    "Total Liabilities Net Minority Interest": "TotalLiabilities",
    "Total Assets": "TotalAssets",
    "Stockholders Equity": "Equity",
}


def fetch_one(symbol: str) -> dict | None:
    for attempt in range(2):
        for suffix in (".NS", ".BO"):
            try:
                bs = yf.Ticker(f"{symbol}{suffix}").balance_sheet
            except Exception:
                bs = None
            if bs is None or bs.empty:
                continue
            latest = bs.iloc[:, 0]
            row = {"Symbol": symbol, "AsOf": str(bs.columns[0].date())}
            for src, dst in FIELDS.items():
                row[dst] = float(latest.loc[src]) if src in latest.index and pd.notna(latest.loc[src]) else None
            if any(row[d] is not None for d in FIELDS.values()):
                return row
        time.sleep(3 * (attempt + 1))
    return None


def main() -> None:
    if not UNIVERSE_PATH.exists():
        raise RuntimeError(f"UNIVERSE_PATH missing: {UNIVERSE_PATH}")
    # keep_default_na=False: "NA" is a real ticker on both markets.
    syms = pd.read_csv(UNIVERSE_PATH, dtype={"Symbol": str}, keep_default_na=False)["Symbol"]
    syms = sorted({s.strip().upper() for s in syms if str(s).strip()})
    print(f"Fetching annual balance sheets for {len(syms)} Nifty Total Market symbols...")
    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for r in ex.map(fetch_one, syms):
            if r:
                rows.append(r)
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
