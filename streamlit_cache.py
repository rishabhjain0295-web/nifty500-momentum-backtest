"""
Shared @st.cache_data-wrapped loaders, used by both app.py and pages/*.py so
navigating between pages doesn't reload the same price data twice. Kept
separate from backtest_engine.py so that module stays Streamlit-agnostic
(usable from the plain CLI script without pulling in a Streamlit runtime).
"""
import datetime as _dt
import json as _json

import pandas as pd
import streamlit as st

from pathlib import Path
from typing import Optional

from backtest_engine import (
    HOURLY_DIR,
    STOCKS_DIR,
    load_2h_ohlc,
    load_15min_full_ohlc,
    load_30min_upstox_full_ohlc,
    load_benchmark,
    load_ca_debt_ratios,
    load_correction_instrument_daily,
    load_ebitda_wide,
    load_in_debt_ratios,
    load_current_universe,
    load_daily_ohlc,
    load_daily_prices,
    load_fno_symbols,
    load_gold_series,
    load_hourly_full_ohlc,
    load_hourly_ohlc,
    load_hourly_upstox_full_ohlc,
    load_hourly_upstox_ohlc,
    load_liquid_series,
    load_membership_matrix,
    load_mutual_fund_nav,
    load_prices,
    load_universe_df,
    load_universe_symbols,
)
from ema_rs_rotation_engine import load_data as load_ema_rs_data

# --- Durable sidebar-settings persistence ------------------------------------
# Filter/widget values normally live only in session_state (reset on page
# reload). Persist them to a host-local JSON file (same model as the broker
# credential caches: .streamlit/, gitignored, written on every change) so
# settings survive reloads/new sessions on this deployment. Keys are the
# per-universe slot names ("flt_<name>@<universe>") plus map slots below.
_SETTINGS_PATH = Path(__file__).resolve().parent / ".streamlit" / "filter_settings.json"


def _load_persisted_settings() -> dict:
    try:
        if _SETTINGS_PATH.exists():
            return _json.loads(_SETTINGS_PATH.read_text())
    except Exception:
        pass
    return {}


def _persist_setting(slot: str, value) -> None:
    try:
        data = _load_persisted_settings()
        if isinstance(value, (_dt.date, _dt.datetime)):
            value = value.isoformat()
        elif hasattr(value, "item"):  # numpy scalars
            value = value.item()
        data[slot] = value
        _SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        _SETTINGS_PATH.write_text(_json.dumps(data))
    except Exception:
        pass


def _persisted_value(slot: str, default):
    data = _load_persisted_settings()
    if slot not in data:
        return default
    v = data[slot]
    if isinstance(v, str) and isinstance(default, pd.Timestamp):
        try:
            return pd.Timestamp(v)
        except Exception:
            return default
    if isinstance(v, str) and isinstance(default, _dt.date) and not isinstance(default, _dt.datetime):
        try:
            return _dt.date.fromisoformat(v[:10])
        except Exception:
            return default
    return v


@st.cache_data(show_spinner="Loading stock price history...")
def cached_load_prices(price_col: str, freq: str = "ME", stocks_dir: Path = STOCKS_DIR) -> pd.DataFrame:
    # stocks_dir selects the market: data/stocks/ (default, NSE) or
    # data/us_stocks/ (S&P 500 / NASDAQ-100) -- see stocks_dir_for_universe.
    # Path is hashable, so it works as part of the cache key.
    return load_prices(price_col, freq, stocks_dir)


@st.cache_data(show_spinner="Loading benchmark...")
def cached_load_benchmark(price_col: str, freq: str = "ME", benchmark_file: str = "NIFTY500.csv") -> pd.Series:
    return load_benchmark(price_col, freq, benchmark_file)


@st.cache_data(show_spinner="Loading gold price history...")
def cached_load_gold(price_col: str) -> pd.Series:
    return load_gold_series(price_col)


@st.cache_data(show_spinner="Loading daily price history...")
def cached_load_daily_prices(price_col: str, stocks_dir: Path = STOCKS_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_daily_prices(price_col, stocks_dir)


@st.cache_data(show_spinner="Loading Canada debt-ratio data...")
def cached_load_ca_debt_ratios(metric: str) -> pd.Series:
    return load_ca_debt_ratios(metric)


@st.cache_data(show_spinner="Loading India debt-ratio data...")
def cached_load_in_debt_ratios(metric: str) -> pd.Series:
    return load_in_debt_ratios(metric)


@st.cache_data(show_spinner="Loading quarterly EBITDA data...")
def cached_load_ebitda_wide() -> pd.DataFrame:
    return load_ebitda_wide()


@st.cache_data(show_spinner="Loading point-in-time membership calendar...")
def cached_load_membership(dates: tuple, symbols: tuple) -> pd.DataFrame:
    return load_membership_matrix(pd.DatetimeIndex(dates), pd.Index(symbols))


@st.cache_data(show_spinner="Loading current Nifty 500 constituent list...")
def cached_load_current_universe() -> pd.DataFrame:
    return load_current_universe()


@st.cache_data(show_spinner="Loading liquid fund (LIQUIDBEES) price history...")
def cached_load_liquid(price_col: str) -> pd.Series:
    return load_liquid_series(price_col)


@st.cache_data(show_spinner="Loading daily OHLC history for swing trading (this can take ~20s)...")
def cached_load_daily_ohlc(stocks_dir: Path = STOCKS_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return load_daily_ohlc(stocks_dir)


@st.cache_data(show_spinner="Loading hourly price history for the EMA swing strategy...")
def cached_load_hourly_ohlc(hourly_dir: Path = HOURLY_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_hourly_ohlc(hourly_dir)


@st.cache_data(show_spinner="Loading hourly OHLC history for the ORB strategy...")
def cached_load_hourly_full_ohlc(hourly_dir: Path = HOURLY_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return load_hourly_full_ohlc(hourly_dir)


@st.cache_data(show_spinner="Building 2-hour bars from hourly price history...")
def cached_load_2h_ohlc(hourly_dir: Path = HOURLY_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_2h_ohlc(hourly_dir)


@st.cache_data(show_spinner="Loading 15-minute OHLC history for the RSI Reversal strategy (~60 day window)...")
def cached_load_15min_full_ohlc() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return load_15min_full_ohlc()


@st.cache_data(show_spinner="Loading 30-minute price history (Upstox, ~4.5 years)...")
def cached_load_30min_upstox_full_ohlc() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return load_30min_upstox_full_ohlc()


@st.cache_data(show_spinner="Building hourly bars from 30-minute Upstox price history (~4.5 years)...")
def cached_load_hourly_upstox_ohlc() -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_hourly_upstox_ohlc()


@st.cache_data(show_spinner="Building hourly OHLC bars from 30-minute Upstox price history for ORB (~4.5 years)...")
def cached_load_hourly_upstox_full_ohlc() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return load_hourly_upstox_full_ohlc()


@st.cache_data(show_spinner="Loading F&O eligible stock list...")
def cached_load_fno_symbols() -> set[str]:
    return load_fno_symbols()


@st.cache_data(show_spinner="Loading universe constituent list...")
def cached_load_universe_symbols(name: str) -> set[str]:
    return load_universe_symbols(name)


@st.cache_data(show_spinner="Loading universe constituent list...")
def cached_load_universe_df(name: str) -> pd.DataFrame:
    return load_universe_df(name)


@st.cache_data(show_spinner="Loading price history for correction-triggered lumpsum...")
def cached_load_correction_instrument(name: str, price_col: str) -> pd.Series:
    return load_correction_instrument_daily(name, price_col)


@st.cache_data(show_spinner="Loading mutual fund NAV history...")
def cached_load_mutual_fund_nav(name: str) -> pd.Series:
    return load_mutual_fund_nav(name)


@st.cache_data(show_spinner="Loading spot index / ETF price history...")
def cached_load_ema_rs_data(equity_leg: str, price_col: str) -> tuple[pd.Series, dict, str]:
    return load_ema_rs_data(equity_leg, price_col)


# --- Shared Universe selection across pages ---------------------------------
# The Backtest, SIP, Swing and Broker Holdings pages share ONE logical
# selection, stored as a plain (non-widget) session_state value
# "universe_select". A single widget key shared across pages does NOT work
# reliably here: Streamlit resets a keyed widget to its `index` default when
# first instantiated on a new page if that page's options differ (the old
# Ranker page used to offer an extra "All ~970 symbols" entry, which made a
# shared key come back as Nifty 500). So each page has its OWN widget key,
# synced FROM the shared value before instantiation (sync_universe_widget)
# and writing BACK via on_change (_save_universe_choice) on every change.
def sync_universe_widget(page_key: str, options) -> str:
    """Set this page's Universe widget state from the shared selection
    (resetting to Nifty 500 if this page's options don't contain it).
    Must be called BEFORE the selectbox is instantiated in this run."""
    shared = st.session_state.get("universe_select")
    if shared is None:
        shared = _persisted_value("__universe__", "Nifty 500")
    if shared not in options:
        shared = "Nifty 500"
    st.session_state["universe_select"] = shared
    st.session_state[page_key] = shared
    return shared


def _save_universe_choice(page_key: str) -> None:
    """on_change callback: persist this page's widget value as the shared
    selection, so other pages pick it up on their next sync."""
    st.session_state["universe_select"] = st.session_state[page_key]
    _persist_setting("__universe__", st.session_state[page_key])


# --- Rebalancing-frequency selection (per universe) --------------------------
# Stored per universe so Canada 500 can default to Weekly while the Indian
# universes keep Monthly, and a user's explicit choice for one universe
# doesn't leak into another. The ranking table in the Backtest page's All
# trades section reads the same value.
DEFAULT_FREQ_BY_UNIVERSE = {"Canada 500": "Weekly"}


def default_freq_for_universe(universe_label: str) -> str:
    return DEFAULT_FREQ_BY_UNIVERSE.get(universe_label, "Monthly")


def sync_freq_widget(page_key: str, options, universe_label: Optional[str] = None) -> str:
    """Set this page's Rebalancing-frequency widget state from the shared
    selection. Must be called BEFORE the radio is instantiated.

    With ``universe_label``, the value is read from (and written back to)
    the per-universe map, falling back to Canada 500 -> Weekly / others ->
    Monthly. Without it, the legacy single global value is used."""
    if universe_label is None:
        shared = st.session_state.get("rebal_freq_select")
        if shared is None:
            shared = _persisted_value("freq", "Monthly")
        if shared not in options:
            shared = "Monthly"
        st.session_state["rebal_freq_select"] = shared
        st.session_state[page_key] = shared
        return shared
    freq_map = st.session_state.get("rebal_freq_by_universe") or {}
    st.session_state["rebal_freq_by_universe"] = freq_map
    if universe_label not in freq_map:
        _persisted = _persisted_value(f"freq@{universe_label}", None)
        if _persisted is not None:
            freq_map[universe_label] = _persisted
    default = default_freq_for_universe(universe_label)
    shared = freq_map.get(universe_label, default)
    if shared not in options:
        shared = default if default in options else "Monthly"
    freq_map[universe_label] = shared
    st.session_state["rebal_freq_select"] = shared
    st.session_state[page_key] = shared
    return shared


def _save_freq_choice(page_key: str, universe_label: Optional[str] = None) -> None:
    """on_change callback: persist this page's frequency as the shared
    selection (per universe when a label is supplied), so other pages pick
    it up on their next sync."""
    value = st.session_state[page_key]
    st.session_state["rebal_freq_select"] = value
    _persist_setting(f"freq@{universe_label}" if universe_label is not None else "freq", value)
    if universe_label is not None:
        freq_map = st.session_state.get("rebal_freq_by_universe") or {}
        freq_map[universe_label] = value
        st.session_state["rebal_freq_by_universe"] = freq_map


# --- Starting capital default (per universe) ---------------------------------
# Canada 500 starts at CAD 5,000 (matches the small Wealthsimple personal
# account used for live rebalances); other universes keep Rs 1,00,000.
DEFAULT_START_CAPITAL_BY_UNIVERSE = {"Canada 500": 5_000.0, "Canada + Nifty 500": 5_000.0,
                                     "Canada + Nifty Total Market": 5_000.0}


def default_start_capital_for_universe(universe_label: str) -> float:
    return float(DEFAULT_START_CAPITAL_BY_UNIVERSE.get(universe_label, 100_000.0))


def sync_start_capital_widget(page_key: str, universe_label: str) -> float:
    """Set the Starting-capital widget from the per-universe default/map.
    Must be called BEFORE the number_input is instantiated."""
    cap_map = st.session_state.get("start_capital_by_universe") or {}
    st.session_state["start_capital_by_universe"] = cap_map
    if universe_label not in cap_map:
        _pv = _persisted_value(f"start_capital@{universe_label}", None)
        if _pv is not None:
            cap_map[universe_label] = float(_pv)
    value = cap_map.get(universe_label, default_start_capital_for_universe(universe_label))
    st.session_state[page_key] = float(value)
    return float(value)


def _save_start_capital_choice(page_key: str, universe_label: str) -> None:
    """on_change callback: remember this universe's edited starting capital."""
    cap_map = st.session_state.get("start_capital_by_universe") or {}
    cap_map[universe_label] = float(st.session_state[page_key])
    st.session_state["start_capital_by_universe"] = cap_map
    _persist_setting(f"start_capital@{universe_label}", cap_map[universe_label])


# --- Portfolio size for quantity sizing (per universe) -----------------------
# Same pattern as starting capital, separate map: the All-trades share
# quantities (and the order-preview fallback capital) are sized on this.
# Canada 500 defaults to CAD 5,000 (the small Wealthsimple personal
# account); other universes keep 1,000,000. Edits are remembered per
# universe for the browser session (like starting capital -- a fresh
# session starts again from these defaults).
DEFAULT_PORTFOLIO_SIZE_BY_UNIVERSE = {"Canada 500": 5_000.0, "Canada + Nifty 500": 5_000.0,
                                      "Canada + Nifty Total Market": 5_000.0}


def default_portfolio_size_for_universe(universe_label: str) -> float:
    return float(DEFAULT_PORTFOLIO_SIZE_BY_UNIVERSE.get(universe_label, 1_000_000.0))


def sync_portfolio_size_widget(page_key: str, universe_label: str) -> float:
    """Set the Portfolio-size widget from the per-universe default/map.
    Must be called BEFORE the number_input is instantiated."""
    size_map = st.session_state.get("portfolio_size_by_universe") or {}
    st.session_state["portfolio_size_by_universe"] = size_map
    if universe_label not in size_map:
        _pv = _persisted_value(f"portfolio_size@{universe_label}", None)
        if _pv is not None:
            size_map[universe_label] = float(_pv)
    value = size_map.get(universe_label, default_portfolio_size_for_universe(universe_label))
    st.session_state[page_key] = float(value)
    return float(value)


def _save_portfolio_size_choice(page_key: str, universe_label: str) -> None:
    """on_change callback: remember this universe's edited portfolio size."""
    size_map = st.session_state.get("portfolio_size_by_universe") or {}
    size_map[universe_label] = float(st.session_state[page_key])
    st.session_state["portfolio_size_by_universe"] = size_map
    _persist_setting(f"portfolio_size@{universe_label}", size_map[universe_label])


# --- Shared minimum-price filter (per universe) ------------------------------
# The min-price DEFAULT differs by universe (Rs 10 IN / $1 US+CA / $0 CDRs),
# so a single shared widget key would leak one market's value into another.
# Store the chosen value per universe in a shared dict and sync each page's
# widget from it (same before-instantiation pattern as the universe sync).
def sync_min_price_widget(page_key: str, universe_label: str, default: float) -> float:
    shared_map = st.session_state.get("min_price_by_universe") or {}
    st.session_state["min_price_by_universe"] = shared_map
    if universe_label not in shared_map:
        _pv = _persisted_value(f"min_price@{universe_label}", None)
        if _pv is not None:
            shared_map[universe_label] = _pv
    value = shared_map.get(universe_label, default)
    st.session_state[page_key] = value
    return value


def _save_min_price_choice(page_key: str, universe_label: str) -> None:
    shared_map = st.session_state.get("min_price_by_universe") or {}
    shared_map[universe_label] = st.session_state[page_key]
    st.session_state["min_price_by_universe"] = shared_map
    _persist_setting(f"min_price@{universe_label}", shared_map[universe_label])


# --- Shared filter widgets ---------------------------------------------------
# Ranking filters (lookback/skip per frequency, ranking method, volatility /
# sanity / 52-week / debt screens + thresholds, price field) live under
# "flt_shared_<name>" in session_state. This pattern originally synced a
# separate ranker page; the ranking is now just a section of the Backtest
# page, but it still seeds defaults and keeps widget state stable across
# reruns/universe changes.
def sync_shared_widget(page_key: str, shared_key: str, default):
    """Set this page's widget state from the shared filter value (seeding
    the shared value with `default` on first use). Call BEFORE the widget
    is instantiated in this run."""
    if shared_key not in st.session_state:
        st.session_state[shared_key] = _persisted_value(shared_key, default)
    st.session_state[page_key] = st.session_state[shared_key]
    return st.session_state[shared_key]


def _save_shared_choice(page_key: str, shared_key: str) -> None:
    """on_change callback: persist this page's widget value as the shared
    filter selection, so the other page picks it up on its next sync."""
    st.session_state[shared_key] = st.session_state[page_key]
    _persist_setting(shared_key, st.session_state[page_key])


def sync_universe_filter_widget(page_key: str, name: str, universe_label: str, default):
    """Per-universe variant of sync_shared_widget: the shared slot is
    namespaced by universe (flt_<name>@<universe>), so each universe
    remembers its own filter settings and switching away/back restores
    them instead of leaking one shared set across markets."""
    return sync_shared_widget(page_key, f"flt_{name}@{universe_label}", default)


def _save_universe_filter_choice(page_key: str, name: str, universe_label: str) -> None:
    """on_change partner for sync_universe_filter_widget."""
    _save_shared_choice(page_key, f"flt_{name}@{universe_label}")
