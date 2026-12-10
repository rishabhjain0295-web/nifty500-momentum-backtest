"""
Build SYNTHETIC pre-listing price history for the CAD-hedged CDRs in
data/ca_stocks/, spliced onto their actual TSX price history.

Why: CIBC CDRs (NVDA, AAPL, MSFT, ...) only listed in Jan-2022, so in the
Canada 500 / US CDRs universes they are ineligible for every rebalance
before ~2022 (the engine requires lookback price history at both window
ends), and the CDR-only backtest is mostly "cash" years before that. To
measure what including these names would have done over a full history,
we extend each CDR series BACKWARD from its listing date with a synthetic
hedged-CAD reconstruction:

  anchored at the actual CDR price on its listing date, each earlier day
  steps back by that day's USD stock return plus the day's FX forward
  premium, minus CIBC's hedge spread:

      P_syn(t-1) = P_syn(t) / ((1 + r_USD(t)) * (1 + premium(t)))

  premium(t) = (rate_CA(t) - rate_US(t)) / 365 - 0.60%/365

  rate_CA = Bank of Canada Bank Rate (Valet V122530, monthly) - 0.25pp
            (Bank Rate sits ~25bp above the target overnight rate --
            a documented proxy; the target-o_rate series V39045 was
            retired in BoC's Valet renewal and V122530 is the surviving
            series)
  rate_US = 13-week T-bill secondary-market yield (Yahoo ^IRX, daily,
            monthly-averaged) -- a money-market proxy for fed funds

Open/High/Low/Close are scaled from the USD stock's raw fields by the same
per-day factor (Adj_syn / Adj_USD) so intraday shape and dividend/split
adjustment stay consistent; Volume is scaled by the anchor-day ratio.

This is an AS-IF reconstruction, not a tradable price: no CDR existed
before its listing, the premium is a monthly-step approximation of the
forward points CIBC actually used, and the constant 0.60% spread is
CIBC's stated average maximums, not a realised series. Validation on
NVDA (2022-2026, where both exist): synthetic-hedged returns track the
actual CDR closely (realised drag vs USD was ~-1.6%/yr, consistent with
rate differential ~-1.0% plus spread).

STABILITY CONTRACT (the point of the exercise): synthetic rows, once
written, are NEVER rewritten. The generator only fills in missing
pre-listing dates (new CDRs, or US data extending earlier); the weekly
refresh's actual-price top-up (refresh_weekly_data.topup_one_ca) merges
fresh .TO rows over the actual portion only, leaving the synthetic past
byte-identical. Splice boundaries are recorded in
data/ca_stocks/_synthetic_cdr_meta.json. To ever revise history you must
delete a ticker's synthetic rows + its meta entry by hand and regenerate
-- deliberately not offered as a flag, so routine updates cannot rewrite
the past and change backtest results retroactively.

Files: reads data/ca_stocks/<CDR>.csv (actual .TO download from
download_ca_data.py) and data/us_stocks/<UNDERLYING>.csv; rewrites the
ca file as synthetic[<listing] + actual[>=listing]; deletes the CA
consolidated Parquet caches so the next load rebuilds from the spliced
CSVs. Print-only on failure (weekly job must not break on a rates-API
outage): tickers whose rates/underlying data are unavailable are skipped.
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from get_ca_universes import CDR_TICKERS  # noqa: E402

CA_STOCKS_DIR = ROOT / "data" / "ca_stocks"
US_STOCKS_DIR = ROOT / "data" / "us_stocks"
META_PATH = CA_STOCKS_DIR / "_synthetic_cdr_meta.json"

SPREAD_PCT_PER_YEAR = 0.60   # CIBC hedge spread, avg not to exceed 0.60%/yr
CA_RATE_ADJUSTMENT_PP = -0.25  # Bank Rate -> target overnight proxy
METHOD_VERSION = 1


def fetch_ca_rate_monthly() -> pd.Series:
    """Bank of Canada Bank Rate (Valet V122530), monthly, % p.a."""
    url = "https://www.bankofcanada.ca/valet/observations/V122530/json?start_date=1997-01-01"
    for attempt in range(3):
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=90)
            r.raise_for_status()
            obs = r.json()["observations"]
            s = pd.Series(
                {pd.Timestamp(o["d"]): float(o["V122530"]["v"]) for o in obs if o.get("V122530", {}).get("v") not in (None, "")}
            ).sort_index()
            if len(s) > 12:
                return s
        except Exception as e:
            print(f"  BoC rates attempt {attempt+1} failed: {e}", file=sys.stderr)
            time.sleep(5)
    raise RuntimeError("could not fetch Bank of Canada rates")


def fetch_us_rate_monthly() -> pd.Series:
    """US 13-week T-bill yield (^IRX), monthly mean of daily %, p.a."""
    df = yf.download("^IRX", start="1997-01-01", progress=False, auto_adjust=False, threads=False)
    if df is None or df.empty:
        raise RuntimeError("could not fetch ^IRX")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df["Close"].dropna().resample("ME").mean()


def daily_net_premium(ca_m: pd.Series, us_m: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Net daily forward premium (decimal) per date: (CA-US)/100/365 - spread/365.
    Monthly rates are forward-filled onto each day (policy/T-bill yields are
    step functions at monthly resolution anyway)."""
    # BoC obs are stamped month-START, ^IRX resample month-END -- align on
    # calendar Periods or the subtraction is all-NaN (found in practice).
    ca_p = ca_m.groupby(ca_m.index.to_period("M")).mean()
    us_p = us_m.groupby(us_m.index.to_period("M")).mean()
    diff_p = (ca_p + CA_RATE_ADJUSTMENT_PP - us_p).sort_index().ffill()
    months = pd.period_range(dates.min().to_period("M"), dates.max().to_period("M"), freq="M")
    diff_m = diff_p.reindex(months).ffill()
    prem_pct = diff_m.reindex(dates.to_period("M")).values
    return pd.Series(prem_pct / 100.0 / 365.0 - (SPREAD_PCT_PER_YEAR / 100.0) / 365.0, index=dates)


UNDERLYING_MAP = {
    "BRK": "BRK-B",   # Berkshire class B: CDR ticker BRK, US ticker BRK-B
    "VISA": "V",      # Visa class A: CDR ticker VISA, US ticker V
}


def underlying_for(cdr_ticker: str) -> str:
    return UNDERLYING_MAP.get(cdr_ticker, cdr_ticker)


def build_synthetic_rows(ticker, actual: pd.DataFrame, us: pd.DataFrame, premium: pd.Series) -> pd.DataFrame:
    """Synthetic rows for US trading days before the CDR listing, anchored
    backward from the actual listing-date price (see module docstring)."""
    # Bulk .TO downloads pad pre-listing dates with all-NaN rows (e.g.
    # NVDA.TO has 115 empty rows from 2021-08-11 before its 2022-01-26
    # listing) -- the anchor must be the first PRICED row, not the first row.
    actual = actual.dropna(subset=["Adj Close", "Close"])
    if actual.empty:
        return pd.DataFrame()
    first_actual = actual.index.min()
    anchor_price = float(actual.loc[first_actual, "Adj Close"])
    u_adj = us["Adj Close"].dropna().sort_index()
    u_ge = u_adj.index[u_adj.index >= first_actual]
    if len(u_ge) == 0:
        return pd.DataFrame()
    u_ge = u_ge.min()
    if u_ge == first_actual:
        anchor_date, anchor_val = u_ge, anchor_price
    else:
        u_le_candidates = u_adj.index[u_adj.index <= first_actual]
        if len(u_le_candidates) == 0:
            return pd.DataFrame()
        u_le = u_le_candidates.max()
        # Back out the u_le -> u_ge move (spanning the listing boundary) so
        # the synthetic level at u_ge equals the actual listing price.
        move = (u_adj.loc[u_ge] / u_adj.loc[u_le]) * (1.0 + float(premium.get(u_ge, 0.0)))
        anchor_date, anchor_val = u_ge, anchor_price / move
    syn_dates = u_adj.index[u_adj.index < anchor_date]
    if len(syn_dates) == 0:
        return pd.DataFrame()
    # Backward recursion in numpy over the US daily Adj Close grid.
    vals = {}
    cur_date, cur_val = anchor_date, anchor_val
    u_vals = u_adj.values
    u_index = u_adj.index
    anchor_pos = u_index.get_loc(anchor_date)
    for pos in range(anchor_pos - 1, -1, -1):
        nxt = u_index[pos + 1]
        ret = u_vals[pos + 1] / u_vals[pos] - 1.0
        prem = float(premium.get(nxt, float("nan")))
        if pd.isna(prem):  # before rate series start (1997): spread drag only
            prem = -(SPREAD_PCT_PER_YEAR / 100.0) / 365.0
        cur_val = cur_val / ((1.0 + ret) * (1.0 + prem))
        vals[u_index[pos]] = cur_val
    adj_syn = pd.Series(vals).sort_index()
    us_raw = us.reindex(adj_syn.index)
    factor = adj_syn / us_raw["Adj Close"]
    out = pd.DataFrame({
        "Adj Close": adj_syn,
        "Close": us_raw["Close"] * factor,
        "High": us_raw["High"] * factor,
        "Low": us_raw["Low"] * factor,
        "Open": us_raw["Open"] * factor,
        "Volume": (us_raw["Volume"] * (anchor_price / u_adj.loc[anchor_date])).round(),
    })
    out.index.name = "Date"  # match the downloaded files' header exactly
    return out.dropna(subset=["Adj Close", "Close"])


def main() -> None:
    CA_STOCKS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        ca_m = fetch_ca_rate_monthly()
        us_m = fetch_us_rate_monthly()
    except Exception as e:
        print(f"WARNING: synthetic CDR history skipped (rates unavailable): {e}")
        return
    print(f"rates: BoC {ca_m.index.min().date()}..{ca_m.index.max().date()} | "
          f"US T-bill {us_m.index.min().date()}..{us_m.index.max().date()} | spread {SPREAD_PCT_PER_YEAR}%/yr")

    meta = {}
    if META_PATH.exists():
        try:
            meta = json.loads(META_PATH.read_text())
        except Exception:
            meta = {}

    changed_any = False
    for tick in CDR_TICKERS:
        ca_path = CA_STOCKS_DIR / f"{tick}.csv"
        us_path = US_STOCKS_DIR / f"{underlying_for(tick)}.csv"
        if not ca_path.exists() or not us_path.exists():
            print(f"  {tick}: skip (ca={ca_path.exists()} us={us_path.exists()})")
            continue
        existing = pd.read_csv(ca_path, index_col=0, parse_dates=True)
        us = pd.read_csv(us_path, index_col=0, parse_dates=True)
        entry = meta.get(tick)
        if entry:
            # Already generated: synthetic rows are immutable, full stop.
            # (Generation always starts at the US file's first usable row,
            # so there is never an "extension" to apply on later runs --
            # US downloads only ever append new dates at the recent end.)
            print(f"  {tick}: synthetic already present (until {entry.get('synthetic_until')}), unchanged")
            continue

        premium = daily_net_premium(ca_m, us_m, us.index)
        existing_clean = existing.dropna(subset=["Adj Close", "Close"])
        syn = build_synthetic_rows(tick, existing_clean, us, premium)
        if syn.empty:
            print(f"  {tick}: no synthetic rows needed/possible")
            continue
        merged = pd.concat([syn, existing_clean]).sort_index()
        merged = merged[~merged.index.duplicated(keep="last")]
        merged.to_csv(ca_path)
        meta[tick] = {
            "synthetic_until": str(syn.index.max().date()),
            "first_actual_date": str(existing_clean.index.min().date()),
            "method_version": METHOD_VERSION,
            "spread_pct_per_year": SPREAD_PCT_PER_YEAR,
        }
        changed_any = True
        print(f"  {tick}: synthetic {syn.index.min().date()}..{syn.index.max().date()} "
              f"({len(syn)} rows) spliced to actual from {existing_clean.index.min().date()}")

    if changed_any:
        META_PATH.write_text(json.dumps(meta, indent=2, sort_keys=True))
        # Force consolidated-cache rebuild on next load (stale 220-col cache
        # would otherwise hide the extended histories).
        for pq in CA_STOCKS_DIR.glob("_consolidated_*.parquet"):
            pq.unlink()
        print("synthetic CDR history updated; CA parquet caches invalidated")


if __name__ == "__main__":
    main()
