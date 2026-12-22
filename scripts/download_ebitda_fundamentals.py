"""
Download quarterly EBITDA history for the Indian (Nifty Total Market,
.NS tickers) and Canadian (TSX Composite primary listings, .TO tickers)
names the combined universes rank, via Yahoo Finance
(Ticker.quarterly_income_stmt, "Normalized EBITDA" row), to
data/fundamentals/ebitda_quarterly.csv (long form:
Market,Symbol,PeriodEnd,EBITDA, in native reporting currency as
reported by Yahoo -- the QoQ growth computed from it is unitless).

Why: the strategy's EBITDA QoQ growth screen (app.py sidebar) ranks
only names whose latest reported quarter's EBITDA grew vs the prior
quarter. Yahoo only returns the last ~5 quarters per ticker, so the
stored history covers roughly the last 5 quarters -- quarters before
that window simply have no data and the screen is fail-open (exempt)
there, like the debt-ratio screen. Banks/insurers often report no
Normalized EBITDA row at all (HDFCBANK, RY) and are likewise exempt --
EBITDA is not a meaningful margin concept for them anyway.

Point-in-time use: the backtest aligns each rebalance to the most
recent quarter ENDED at least EBITDA_LAG_DAYS (45, in backtest_engine)
before the rebalance date, so results are not known before they are
filed. Yahoo figures can be restated after the fact -- this is a
free-data approximation, not audited point-in-time fundamentals.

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
OUT_PATH = ROOT / "data" / "fundamentals" / "ebitda_quarterly.csv"
sys.path.insert(0, str(ROOT / "scripts"))
from get_ca_universes import CDR_TICKERS  # noqa: E402

EBITDA_ROW_CANDIDATES = ("Normalized EBITDA", "EBITDA")


def _ebitda_series(ticker: str) -> pd.Series | None:
    try:
        q = yf.Ticker(ticker).quarterly_income_stmt
    except Exception:
        return None
    if q is None or q.empty:
        return None
    for row in EBITDA_ROW_CANDIDATES:
        if row in q.index:
            s = pd.to_numeric(q.loc[row], errors="coerce")
            return s.dropna()
    return None


def fetch_one(market: str, symbol: str) -> list[dict]:
    suffixes = [".NS", ".BO"] if market == "IN" else [".TO"]
    for attempt in range(2):
        for suffix in suffixes:
            s = _ebitda_series(f"{symbol}{suffix}")
            if s is not None and len(s):
                return [{"Market": market, "Symbol": symbol,
                         "PeriodEnd": str(pd.Timestamp(ts).date()),
                         "EBITDA": float(v)}
                        for ts, v in s.items()]
        time.sleep(3 * (attempt + 1))
    return []


def main() -> None:
    jobs: list[tuple[str, str]] = []
    in_path = ROOT / "data" / "universes" / "niftytotalmarket.csv"
    if in_path.exists():
        syms = pd.read_csv(in_path, dtype={"Symbol": str}, keep_default_na=False)["Symbol"]
        jobs += [("IN", s.strip().upper()) for s in syms if str(s).strip()]
    ca_path = ROOT / "data" / "universes" / "tsxcomposite.csv"
    if ca_path.exists():
        syms = pd.read_csv(ca_path, dtype={"Symbol": str}, keep_default_na=False)["Symbol"]
        jobs += [("CA", s.strip().upper()) for s in syms
                 if str(s).strip() and s.strip().upper() not in set(CDR_TICKERS)]
    jobs = sorted(set(jobs))
    print(f"Fetching quarterly EBITDA for {len(jobs)} symbols...")
    rows: list[dict] = []
    fetched: set[tuple[str, str]] = set()
    with ThreadPoolExecutor(max_workers=6) as ex:
        for market, symbol, got in ex.map(lambda j: (j[0], j[1], fetch_one(*j)), jobs):
            rows.extend(got)
            if got:
                fetched.add((market, symbol))
    print(f"Got EBITDA history for {len(fetched)}/{len(jobs)} symbols "
          f"({sum(1 for r in rows if r['Market'] == 'IN')} IN / "
          f"{sum(1 for r in rows if r['Market'] == 'CA')} CA quarters).")
    new_df = pd.DataFrame(rows, columns=["Market", "Symbol", "PeriodEnd", "EBITDA"])
    if OUT_PATH.exists():
        old = pd.read_csv(OUT_PATH, dtype={"Symbol": str}, keep_default_na=False)
        keep = old[~old.apply(lambda r: (str(r["Market"]), str(r["Symbol"])) in fetched, axis=1)]
        new_df = pd.concat([keep, new_df], ignore_index=True)
    new_df = (new_df.drop_duplicates(subset=["Market", "Symbol", "PeriodEnd"])
              .sort_values(["Market", "Symbol", "PeriodEnd"]))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_df.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(new_df)} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()
