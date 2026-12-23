"""
Weekly data refresh, run on a schedule (see the "schedule" cloud-agent
routine set up alongside this script) so the Backtest page's live ranking
-- and every other page's most recent month/week -- doesn't go stale
between sessions.

Does five things (each covering ALL THREE markets -- India in data/stocks/,
the US S&P 500 / NASDAQ-100 in data/us_stocks/, Canada's S&P/TSX Composite
in data/ca_stocks/, see scripts/download_us_data.py / download_ca_data.py):
  1. Tops up data/stocks/*.csv, data/us_stocks/*.csv, data/ca_stocks/*.csv and
     data/index/{NIFTY500,NIFTY50,NIFTY100}.csv (India) plus
     data/index/{SP500,NASDAQ100}.csv (US) and data/index/TSX.csv (Canada)
     with the last ~45 days of daily
     OHLCV (yfinance), merged into each existing file (overlapping days are
     overwritten with the fresh fetch, in case of a late adjustment/split;
     new days are appended). Full re-download per symbol would also work
     but is much slower and unnecessary -- these files already have the
     long history, they just need topping up. US tickers are fetched bare
     (AAPL), Indian ones with ".NS" -- the two directories are topped up
     separately for exactly that reason. On a first run where
     data/us_stocks/ is still empty (no us_stocks.zip asset uploaded yet),
     the US side falls back to download_us_data.py's full download instead.
  2. Re-downloads data/universes/*.csv (get_nse_universes.py for the NSE
     indices, get_us_universes.py for S&P 500 / NASDAQ-100) and
     data/fno_stocks.csv (get_fno_list.py) -- current-snapshot lists,
     cheap to just refresh outright rather than top up.
  3. Rebuilds the consolidated Parquet price cache (data/stocks/ and
     data/us_stocks/ _consolidated_{adjclose,close,open}.parquet -- see
     backtest_engine.load_wide_daily_field) from the just-topped-up CSVs,
     and includes each in its zip below -- so a freshly booted app reads
     three fast binary files per market instead of parsing ~1000 CSVs
     itself (which used to be the dominant cost of a cold start, paid out
     TWICE on the Backtest page alone).
  4. Re-zips data/stocks/, data/us_stocks/ and data/ca_stocks/ (CSVs + the
     Parquet cache each) and data/us_hourly/ + data/ca_hourly/ (CSVs;
     hourly bars are topped up with the last 14 days and trimmed to a
     rolling 730-day window, see topup_us_hourly/topup_ca_hourly) and
     re-uploads them as the stocks.zip / us_stocks.zip / ca_stocks.zip /
     us_hourly.zip / ca_hourly.zip GitHub Release assets the deployed app
     bootstraps from (gh release upload --clobber) -- all directories are
     gitignored (too large for git), this is the only way the deployed app
     sees the refresh. A failure uploading a US/CA zip specifically warns
     but does NOT fail the run -- the Indian refresh must never be blocked
     by the newer assets. (India's own hourly/15min/30min dirs remain
     bootstrap-only, as before.)
  5. Commits and pushes data/index/, data/universes/, and data/fno_stocks.csv
     (these ARE small enough to live in git directly). data/index/ was
     topped up in step 1 but NOT committed here for a long stretch -- a
     real bug (git add only listed data/universes + data/fno_stocks.csv),
     which silently discarded every week's index refresh the moment the
     ephemeral GitHub Actions runner shut down. The benchmark file
     (data/index/NIFTY500.csv) was stuck weeks in the past in git even
     though data/stocks/ (re-uploaded separately as a Release asset) kept
     updating -- and since app.py aligns strat_rets to the benchmark's own
     index (strat_rets.reindex(bench_rets.index)), this silently truncated
     every page's results to whatever the stale benchmark still covered.

Does NOT touch data/hourly/, data/15min/, or data/etfs/ -- out of scope
for this specific request (the live ranking uses data/stocks + the
universe lists), and those have their own separate, shorter-window
refresh cadences that would need their own script if ever needed.

The deployed Streamlit Cloud app still needs a manual Reboot to pick up
a refreshed stocks.zip -- ensure_stock_data() only bootstraps once per
container (no-op if data/stocks/ already has files), it doesn't
periodically re-check the Release asset. This script updates the SOURCE
data; reflecting it in the live app is still a manual step.
"""
import subprocess
import sys
import time
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

STOCKS_DIR = ROOT / "data" / "stocks"
US_STOCKS_DIR = ROOT / "data" / "us_stocks"
CA_STOCKS_DIR = ROOT / "data" / "ca_stocks"
US_HOURLY_DIR = ROOT / "data" / "us_hourly"
CA_HOURLY_DIR = ROOT / "data" / "ca_hourly"
INDEX_DIR = ROOT / "data" / "index"

TOPUP_PERIOD = "45d"
HOURLY_TOPUP_PERIOD = "14d"  # weekly job only needs the newly formed bars; files keep a rolling 730d window (Yahoo's 60m cap)
HOURLY_WINDOW_DAYS = 730
MAX_RETRIES = 3
RETRY_SLEEP = 5


def download_recent(ticker: str):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            df = yf.download(ticker, period=TOPUP_PERIOD, progress=False, auto_adjust=False, threads=False)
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


def _normalise_index(index):
    """Coerce an index (mixed strings/Timestamps/tz-aware, e.g. hourly CSVs
    whose '+00:00'/'-04:00'/'-05:00' offsets span DST) to a single
    tz-aware UTC DatetimeIndex. Without this, pd.read_csv(parse_dates=True)
    can leave a mixed str/Timestamp object index and sort_index() crashes
    with \"'<' not supported between instances of 'Timestamp' and 'str'\"
    (fresh yfinance frames are tz-aware; stored CSV rows may parse as
    strings when their offset differs from the first row's)."""
    for kwargs in ({"format": "ISO8601"}, {}):
        try:
            out = pd.to_datetime(index, utc=True, errors="coerce", **kwargs)
        except Exception:
            continue
        if len(out) == 0 or bool(out.notna().any()):
            return out
    return pd.to_datetime(index, utc=True, errors="coerce")


def _merge_fresh(path: Path, fresh) -> bool:
    try:
        existing = pd.read_csv(path, index_col=0, parse_dates=True)
    except Exception:
        return False
    existing.index = _normalise_index(existing.index)
    existing = existing[existing.index.notna()]
    fresh = fresh.copy()
    fresh.index = _normalise_index(fresh.index)
    fresh = fresh[fresh.index.notna()]
    if fresh.empty:
        return False
    fresh.index.name = existing.index.name
    combined = pd.concat([existing[~existing.index.isin(fresh.index)], fresh]).sort_index()
    # Write naive UTC wall-clock (the convention the hourly loaders already
    # reduce tz-aware indexes to via tz_localize(None), and identical numbers
    # for the '+00:00' files yfinance currently emits). Date-only (daily)
    # files keep their exact 'YYYY-MM-DD' format -- no format churn.
    combined.index = combined.index.tz_localize(None)
    _all_midnight = bool(
        ((combined.index.hour == 0) & (combined.index.minute == 0)
         & (combined.index.second == 0) & (combined.index.nanosecond == 0)).all())
    combined.to_csv(path, date_format="%Y-%m-%d" if _all_midnight else None)
    return True


def _usable_fresh(fresh) -> bool:
    """A bulk/recent Yahoo timeout can return a full-length all-NaN frame --
    non-empty but price-less (see download_ca_data.py's _usable)."""
    return (
        fresh is not None and not fresh.empty
        and "Close" in fresh.columns and fresh["Close"].notna().any()
    )


def topup_one(path: Path, ticker: str) -> bool:
    fresh = download_recent(ticker)
    if fresh is None or fresh.empty:
        return False
    return _merge_fresh(path, fresh)


def topup_one_ca(path: Path, symbol: str) -> bool:
    """Canadian top-up: TSX (.TO) first, TSX Venture (.V) fallback -- symbols
    are stored bare (Yahoo slug form, e.g. AP-UN), the suffix is added here,
    exactly like ".NS" for Indian symbols in topup_stocks."""
    for suffix in (".TO", ".V"):
        fresh = download_recent(f"{symbol}{suffix}")
        if _usable_fresh(fresh):
            return _merge_fresh(path, fresh)
    return False


def download_recent_hourly(ticker: str):
    """Hourly counterpart of download_recent (14d of 60m bars)."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            df = yf.download(ticker, period=HOURLY_TOPUP_PERIOD, interval="60m",
                             progress=False, auto_adjust=False, threads=False)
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


def _trim_hourly_window(path: Path) -> None:
    """Keep only the trailing HOURLY_WINDOW_DAYS of bars (Yahoo's 60m cap) so
    weekly merges don't grow the files unboundedly like a fresh download."""
    try:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
    except Exception:
        return
    if df.empty:
        return
    cutoff = df.index.max() - pd.Timedelta(days=HOURLY_WINDOW_DAYS)
    trimmed = df[df.index >= cutoff]
    if len(trimmed) != len(df):
        trimmed.to_csv(path)


def _topup_hourly_market(out_dir: Path, candidates_of, label: str, symbols=None):
    """Weekly top-up for one hourly directory (US/CA): bulk-fetch the last
    HOURLY_TOPUP_PERIOD of 60m bars per chunk, merge into existing files
    (fresh rows win on overlap), trim to the rolling window. Empty dir
    (no zip asset uploaded yet) falls back to the full download in
    download_us_ca_hourly_data.py, mirroring the daily markets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if symbols is None:
        symbols = sorted(f.stem for f in out_dir.glob("*.csv"))
    if not symbols:
        print(f"{out_dir} is empty -- running the full hourly download "
              f"(scripts/download_us_ca_hourly_data.py) instead of a top-up...")
        import download_us_ca_hourly_data as hoc
        files, fmt, failed_name = hoc.MARKETS[out_dir.name]
        hoc.download_market(out_dir.name, files, fmt, failed_name)
        return
    import download_us_ca_hourly_data as hoc

    print(f"Topping up {len(symbols)} {label} hourly symbols in {out_dir} (period={HOURLY_TOPUP_PERIOD})...")
    failed = []
    for start in tqdm(range(0, len(symbols), 25), desc=f"Topping up {out_dir.name}"):
        chunk = symbols[start:start + 25]
        primary = [candidates_of(s)[0] for s in chunk]
        try:
            bulk = yf.download(primary, period=HOURLY_TOPUP_PERIOD, interval="60m",
                               progress=False, auto_adjust=False, threads=True)
        except Exception as e:
            print(f"  Chunk starting {chunk[0]} failed wholesale ({e}) -- retrying per-symbol.",
                  file=sys.stderr)
            bulk = None
        for sym in chunk:
            path = out_dir / f"{sym}.csv"
            df = hoc._slice_ticker(bulk, candidates_of(sym)[0]) if bulk is not None else pd.DataFrame()
            if not hoc._usable(df):
                for tk in candidates_of(sym):
                    df = download_recent_hourly(tk)
                    if hoc._usable(df):
                        break
            if not hoc._usable(df) or not _merge_fresh(path, df):
                failed.append(sym)
                continue
            _trim_hourly_window(path)
        time.sleep(0.3)
    print(f"  {len(symbols) - len(failed)} refreshed, {len(failed)} failed (kept as-is).")
    if failed:
        print("  Failed:", failed[:20], "..." if len(failed) > 20 else "")


def topup_us_hourly(symbols=None):
    return _topup_hourly_market(US_HOURLY_DIR, lambda s: [s], "US", symbols)


def topup_ca_hourly(symbols=None):
    return _topup_hourly_market(CA_HOURLY_DIR, lambda s: [f"{s}.TO", f"{s}.V"], "CA", symbols)


def topup_stocks():
    # Self-heal missing daily files: symbols newly added to an NSE universe
    # list (e.g. Nifty Total Market additions like TIMEX/MBAPL) have no
    # file yet, and the top-up loop below only refreshes existing files --
    # without this they stay absent from every ranking forever. Download
    # full history for bare symbols in data/universes/nifty*.csv only
    # (merged CA_/IN_ lists and US/CA lists are not NSE-daily symbols).
    try:
        _need: set[str] = set()
        for _f in (ROOT / "data" / "universes").glob("nifty*.csv"):
            _need |= set(pd.read_csv(_f, dtype=str, keep_default_na=False)["Symbol"]
                         .str.strip().str.upper())
        _missing = sorted(s for s in _need if s and not (STOCKS_DIR / f"{s}.csv").exists())
        for _sym in _missing:
            _ok = False
            for _attempt in range(3):
                try:
                    import yfinance as _yf
                    # Prefer whichever exchange carries the LONGER history
                    # (.BO for BSE-first names like TIMEX, whose .NS series
                    # starts only at its recent NSE listing).
                    _best = None
                    for _suf in (".NS", ".BO"):
                        _df = _yf.download(f"{_sym}{_suf}", start="2008-01-01", progress=False,
                                           auto_adjust=False, threads=False)
                        if _df is not None and not _df.empty:
                            if isinstance(_df.columns, pd.MultiIndex):
                                _df.columns = _df.columns.get_level_values(0)
                            if _best is None or len(_df) > len(_best):
                                _best = _df
                    if _best is not None:
                        _cols = [c for c in ["Adj Close", "Close", "High", "Low", "Open", "Volume"]
                                 if c in _best.columns]
                        _best[_cols].to_csv(STOCKS_DIR / f"{_sym}.csv")
                        _ok = True
                        break
                except Exception:
                    pass
                time.sleep(3)
            print(f"  missing-symbol download {_sym}: {'ok' if _ok else 'FAILED (kept absent)'}")
            time.sleep(0.3)
    except Exception as e:
        print(f"  WARNING: missing-symbol self-heal failed: {e}")
    symbols = sorted(f.stem for f in STOCKS_DIR.glob("*.csv"))
    print(f"Topping up {len(symbols)} symbols in {STOCKS_DIR} (period={TOPUP_PERIOD})...")
    failed = []
    for sym in tqdm(symbols, desc="Topping up data/stocks"):
        ok = topup_one(STOCKS_DIR / f"{sym}.csv", f"{sym}.NS")
        if not ok:
            failed.append(sym)
        time.sleep(0.2)
    print(f"  {len(symbols) - len(failed)} refreshed, {len(failed)} failed (kept as-is).")
    if failed:
        print("  Failed:", failed[:20], "..." if len(failed) > 20 else "")
    # Self-heal hourly symbols in the universe but with no file yet (e.g.
    # CDRs added to tsxcomposite.csv after the bootstrapped zip was
    # packaged): download_market fetches ONLY missing files, so new names
    # actually ship in the re-uploaded zip instead of staying absent forever.
    try:
        _files, _fmt, _failed_name = hoc.MARKETS[out_dir.name]
        _missing = [s for s in hoc.symbols_for(_files)
                    if not (out_dir / f"{s}.csv").exists()]
    except Exception as e:
        print(f"  WARNING: could not check missing hourly symbols: {e}")
        _missing = []
    if _missing:
        print(f"  {len(_missing)} universe symbols missing hourly files "
              f"{_missing[:10]}{'...' if len(_missing) > 10 else ''} -- downloading those only...")
        hoc.download_market(out_dir.name, _files, _fmt, _failed_name)


def topup_us_stocks():
    """US counterpart of topup_stocks: same directory-of-CSVs top-up, but
    tickers are fetched bare (AAPL, BRK-B) instead of with ".NS". First run
    (empty/missing data/us_stocks/ -- the us_stocks.zip bootstrap asset
    hasn't been uploaded yet) falls back to download_us_data.py's full
    bulk download, so the weekly job self-heals instead of crashing."""
    US_STOCKS_DIR.mkdir(parents=True, exist_ok=True)
    symbols = sorted(f.stem for f in US_STOCKS_DIR.glob("*.csv"))
    if not symbols:
        print("data/us_stocks/ is empty -- running the full US download "
              "(scripts/download_us_data.py) instead of a top-up...")
        import download_us_data
        download_us_data.download_stocks()
        return
    print(f"Topping up {len(symbols)} US symbols in {US_STOCKS_DIR} (period={TOPUP_PERIOD})...")
    failed = []
    for sym in tqdm(symbols, desc="Topping up data/us_stocks"):
        ok = topup_one(US_STOCKS_DIR / f"{sym}.csv", sym)
        if not ok:
            failed.append(sym)
        time.sleep(0.2)
    print(f"  {len(symbols) - len(failed)} refreshed, {len(failed)} failed (kept as-is).")
    if failed:
        print("  Failed:", failed[:20], "..." if len(failed) > 20 else "")
    # Self-heal (see _topup_hourly_market): universe symbols whose price
    # file is missing from the bootstrapped zip -- notably the CAD-hedged
    # CDRs merged into tsxcomposite.csv -- get a full-history download
    # (missing files only) so they ship in the re-uploaded us_stocks.zip.
    try:
        import download_us_data
        _missing = [s for s in download_us_data.us_universe_symbols()
                    if not (US_STOCKS_DIR / f"{s}.csv").exists()]
    except Exception as e:
        print(f"  WARNING: could not check missing US symbols: {e}")
        _missing = []
    if _missing:
        print(f"  {len(_missing)} universe symbols missing price files "
              f"{_missing[:10]}{'...' if len(_missing) > 10 else ''} -- downloading those only...")
        download_us_data.download_stocks()


def topup_ca_stocks():
    """Canadian counterpart of topup_us_stocks (see there): bare symbols in
    data/ca_stocks/, fetched as .TO with .V fallback (topup_one_ca). Empty
    dir (no ca_stocks.zip asset yet) falls back to the full download."""
    CA_STOCKS_DIR.mkdir(parents=True, exist_ok=True)
    symbols = sorted(f.stem for f in CA_STOCKS_DIR.glob("*.csv"))
    if not symbols:
        print("data/ca_stocks/ is empty -- running the full CA download "
              "(scripts/download_ca_data.py) instead of a top-up...")
        import download_ca_data
        download_ca_data.download_stocks()
        return
    print(f"Topping up {len(symbols)} CA symbols in {CA_STOCKS_DIR} (period={TOPUP_PERIOD})...")
    failed = []
    for sym in tqdm(symbols, desc="Topping up data/ca_stocks"):
        ok = topup_one_ca(CA_STOCKS_DIR / f"{sym}.csv", sym)
        if not ok:
            failed.append(sym)
        time.sleep(0.2)
    print(f"  {len(symbols) - len(failed)} refreshed, {len(failed)} failed (kept as-is).")
    if failed:
        print("  Failed:", failed[:20], "..." if len(failed) > 20 else "")
    # Self-heal (see _topup_hourly_market): Canada 500 IS the S&P/TSX
    # Composite INCLUDING the CAD-hedged CDRs (tsxcomposite.csv merges all
    # 40 CDR tickers in). Top-up alone only touches existing files, so a
    # CDR/-name missing from the bootstrapped ca_stocks.zip would never
    # ship. download_stocks() fetches ONLY missing files (full history);
    # the synthetic-CDR step later in main() anchors any new CDR file.
    try:
        import download_ca_data
        _missing = [s for s in download_ca_data.ca_universe_symbols()
                    if not (CA_STOCKS_DIR / f"{s}.csv").exists()]
    except Exception as e:
        print(f"  WARNING: could not check missing CA symbols: {e}")
        _missing = []
    if _missing:
        print(f"  {len(_missing)} universe symbols missing price files "
              f"{_missing[:10]}{'...' if len(_missing) > 10 else ''} -- downloading those only...")
        download_ca_data.download_stocks()


def topup_indices():
    tickers = {"NIFTY500": "^CRSLDX", "NIFTY50": "^NSEI", "NIFTY100": "^CNX100"}
    print("Topping up index files...")
    for name, ticker in tickers.items():
        path = INDEX_DIR / f"{name}.csv"
        if not path.exists():
            continue
        ok = topup_one(path, ticker)
        print(f"  {name}: {'ok' if ok else 'FAILED'}")


def topup_us_indices():
    tickers = {"SP500": "^GSPC", "NASDAQ100": "^NDX"}
    print("Topping up US index files...")
    missing = [name for name in tickers if not (INDEX_DIR / f"{name}.csv").exists()]
    if missing:
        # No existing file to merge into -- fetch the full history (from
        # 1998, like download_us_data.py) rather than a 45-day top-up.
        print(f"  Missing {missing} -- running download_us_data.download_index() for the full history...")
        import download_us_data
        download_us_data.download_index()
        return
    for name, ticker in tickers.items():
        ok = topup_one(INDEX_DIR / f"{name}.csv", ticker)
        print(f"  {name}: {'ok' if ok else 'FAILED'}")


def topup_ca_indices():
    tickers = {"TSX": "^GSPTSE", "SP500H": "XSP.TO"}
    print("Topping up CA index files...")
    missing = [name for name in tickers if not (INDEX_DIR / f"{name}.csv").exists()]
    if missing:
        print(f"  Missing {missing} -- running download_ca_data.download_index() for the full history...")
        import download_ca_data
        download_ca_data.download_index()
        return
    for name, ticker in tickers.items():
        ok = topup_one(INDEX_DIR / f"{name}.csv", ticker)
        print(f"  {name}: {'ok' if ok else 'FAILED'}")


def refresh_universe_lists():
    print("Refreshing NSE universe lists...")
    import get_nse_universes
    get_nse_universes.main()
    print("Refreshing US universe lists (S&P 500, NASDAQ-100)...")
    import get_us_universes
    get_us_universes.main()
    print("Refreshing CA universe list (S&P/TSX Composite)...")
    import get_ca_universes
    get_ca_universes.main()
    print("Refreshing Canada debt-ratio fundamentals (best-effort)...")
    try:
        import download_ca_fundamentals
        download_ca_fundamentals.main()
    except Exception as e:
        print(f"  WARNING: CA fundamentals download failed, keeping previous file: {e}")
    print("Refreshing India debt-ratio fundamentals (best-effort)...")
    try:
        import download_in_debt_fundamentals
        download_in_debt_fundamentals.main()
    except Exception as e:
        print(f"  WARNING: IN fundamentals download failed, keeping previous file: {e}")
    print("Refreshing quarterly EBITDA fundamentals (IN+CA, best-effort)...")
    try:
        import download_ebitda_fundamentals
        download_ebitda_fundamentals.main()
    except Exception as e:
        print(f"  WARNING: EBITDA fundamentals download failed, keeping previous file: {e}")
    print("Refreshing F&O eligible list...")
    import get_fno_list
    get_fno_list.main()


def rebuild_consolidated_cache(stocks_dir: Path = STOCKS_DIR):
    from backtest_engine import _consolidated_parquet_path, load_wide_daily_field

    print(f"Rebuilding consolidated price cache in {stocks_dir} (Adj Close, Close, Open)...")
    for field in ("Adj Close", "Close", "Open"):
        path = _consolidated_parquet_path(field, stocks_dir)
        if path.exists():
            path.unlink()  # force a rebuild from the just-topped-up CSVs, not a stale cache
        wide = load_wide_daily_field(field, stocks_dir)
        print(f"  {field}: {wide.shape[0]} dates x {wide.shape[1]} symbols -> {path.name}")


def reupload_zip(stocks_dir: Path, zip_filename: str, asset_name: str, check: bool = True) -> bool:
    print(f"Re-zipping {stocks_dir}...")
    zip_path = ROOT / "data" / zip_filename
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(stocks_dir.glob("*.csv")) + sorted(stocks_dir.glob("*.parquet")):
            zf.write(f, f.name)
    size_mb = zip_path.stat().st_size / 1e6
    print(f"  {size_mb:.1f} MB")
    print(f"Uploading to GitHub Release data-v1 ({asset_name})...")
    result = subprocess.run(
        ["gh", "release", "upload", "data-v1", str(zip_path), "--clobber"],
        cwd=ROOT, check=False,
    )
    zip_path.unlink()
    if result.returncode != 0:
        msg = f"WARNING: uploading {asset_name} failed (gh exit {result.returncode})."
        if check:
            raise subprocess.CalledProcessError(result.returncode, "gh release upload")
        print(f"{msg} Continuing -- the deployed app keeps the previous {asset_name} "
              "until a later run succeeds.")
        return False
    return True


def reupload_stocks_zip():
    return reupload_zip(STOCKS_DIR, "stocks.zip", "stocks.zip", check=True)


def reupload_us_stocks_zip():
    return reupload_zip(US_STOCKS_DIR, "us_stocks.zip", "us_stocks.zip", check=False)


def reupload_ca_stocks_zip():
    return reupload_zip(CA_STOCKS_DIR, "ca_stocks.zip", "ca_stocks.zip", check=False)


def reupload_us_hourly_zip():
    return reupload_zip(US_HOURLY_DIR, "us_hourly.zip", "us_hourly.zip", check=False)


def reupload_ca_hourly_zip():
    return reupload_zip(CA_HOURLY_DIR, "ca_hourly.zip", "ca_hourly.zip", check=False)


def commit_and_push():
    print("Committing data/index/, data/universes/, and data/fno_stocks.csv...")
    subprocess.run(
        ["git", "add", "data/index", "data/universes", "data/fundamentals", "data/fno_stocks.csv"], check=True, cwd=ROOT,
    )
    status = subprocess.run(
        ["git", "diff", "--cached", "--name-only"], check=True, cwd=ROOT, capture_output=True, text=True,
    )
    if not status.stdout.strip():
        print("  No changes to commit.")
        return
    subprocess.run(
        ["git", "commit", "-m", "Weekly data refresh: index data, universe lists + F&O list\n\n"
         "Automated via the scheduled weekly refresh routine "
         "(scripts/refresh_weekly_data.py).\n\n"
         "Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"],
        check=True, cwd=ROOT,
    )
    subprocess.run(["git", "push"], check=True, cwd=ROOT)
    print("  Pushed.")


def main():
    topup_stocks()
    topup_us_stocks()
    topup_ca_stocks()
    # Synthetic pre-listing CDR history (fill-missing only -- existing
    # synthetic rows are never rewritten; see that script's docstring).
    # Runs after the actual-price top-up so anchors use fresh listing data.
    try:
        import build_synthetic_cdr_history as _synth_cdr
        _synth_cdr.main()
    except Exception as e:
        print(f"WARNING: synthetic CDR history step skipped: {e}")
    topup_indices()
    topup_us_indices()
    topup_ca_indices()
    topup_us_hourly()
    topup_ca_hourly()
    refresh_universe_lists()
    rebuild_consolidated_cache(STOCKS_DIR)
    rebuild_consolidated_cache(US_STOCKS_DIR)
    rebuild_consolidated_cache(CA_STOCKS_DIR)
    reupload_stocks_zip()
    reupload_us_stocks_zip()
    reupload_ca_stocks_zip()
    reupload_us_hourly_zip()
    reupload_ca_hourly_zip()
    commit_and_push()
    print("\nWeekly refresh complete. The deployed Streamlit Cloud app still needs a manual "
          "Reboot to pick up the refreshed stocks.zip.")


if __name__ == "__main__":
    main()
