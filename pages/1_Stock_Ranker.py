"""
Live Nifty 500 momentum ranker: ranks all CURRENT Nifty 500 constituents by
trailing return, using the exact same formula as the backtest engine
(compute_momentum_ranking in backtest_engine.py) -- shows what the momentum
backtest's next scheduled rebalance would pick, as of the latest complete
period in the downloaded data, and lets you check an existing holding's
current rank against a custom exit threshold. Optionally shows the ranking
as of any earlier date instead (snapped to the closest period-end on or
before it) -- e.g. what a past rebalance would have picked, or how a
stock's rank has moved over time. compute_momentum_ranking already takes
an arbitrary as_of_date, so this is purely a UI choice of which date to
pass it, not a new code path.

Rebalancing frequency (Monthly/Weekly) mirrors the Backtest page's option
of the same name -- Weekly re-derives the ranking on a weekly price grid
(lookback/skip in weeks, not months), it isn't just a relabeled monthly
view. See app.py's module docstring for why this needs a different price
series (backtest_engine.load_prices' freq param), not just a different
"as of" date.

Optionally ranks by RISK-ADJUSTED return (trailing return / trailing
annualized volatility, see backtest_engine.compute_trailing_volatility)
instead of absolute return, and/or filters out anything above a chosen
volatility threshold -- same two options as the Backtest page, mirrored
here so a live ranking and a historical backtest can use the identical
selection rule.
"""
import pandas as pd
import streamlit as st

from backtest_engine import (
    UNIVERSES,
    compute_momentum_ranking,
    compute_trailing_volatility,
    drop_incomplete_periods,
    ensure_stock_data,
    currency_for_universe,
    default_min_price_for_universe,
    ensure_stock_data_for_universe,
    is_ca_universe,
    is_us_universe,
    stocks_dir_for_universe,
)
from streamlit_cache import (
    _save_freq_choice,
    _save_min_price_choice,
    _save_shared_choice,
    _save_universe_choice,
    cached_load_ca_debt_ratios,
    cached_load_current_universe,
    cached_load_daily_prices,
    cached_load_prices,
    cached_load_universe_df,
    cached_load_universe_symbols,
    sync_freq_widget,
    sync_min_price_widget,
    sync_shared_widget,
    sync_universe_widget,
)

# Shared "universe_select" state with the Backtest/SIP pages (see app.py):
# the last-selected universe carries over when navigating between pages.
_universe_for_title = st.session_state.get("universe_select", "Nifty 500")
if _universe_for_title not in UNIVERSES:
    _universe_for_title = "Nifty 500"
st.set_page_config(page_title=f"{_universe_for_title} Stock Ranker", layout="wide")

with st.spinner("Fetching price data (first run only)..."):
    ensure_stock_data()

st.title(f"{_universe_for_title} Stock Ranker")
st.caption(
    "Ranks the selected Universe's CURRENT constituents by trailing return (Nifty 500 by "
    "default; S&P 500 / NASDAQ-100 load US prices from data/us_stocks/, Canada 500 / "
    "US CDRs load CAD prices from data/ca_stocks/), using the same "
    "formula as the momentum backtest (see the Backtest page) -- useful for checking what "
    "your next scheduled rebalance would pick, or monitoring an existing portfolio's ranks "
    "against your exit rule."
)

with st.sidebar:
    st.header("Universe")
    universe_options = list(UNIVERSES.keys()) + ["All ~970 symbols (no restriction)"]
    sync_universe_widget("ranker_universe", universe_options)
    universe_label = st.selectbox(
        "Universe", universe_options, index=universe_options.index("Nifty 500"), key="ranker_universe",
        on_change=_save_universe_choice, args=("ranker_universe",),
        help="Restricts ranking to one index's CURRENT constituents (the US S&P 500 / "
             "NASDAQ-100 entries rank US stocks from data/us_stocks/, Canada 500 ranks TSX "
             "stocks from data/ca_stocks/). 'All ~970 symbols' "
             "ranks every Indian symbol in the dataset, including historical/delisted names "
             "kept for backtesting -- not investable, shown for reference only."
    )
    is_us = is_us_universe(universe_label)
    is_ca = is_ca_universe(universe_label)
    is_non_india = is_us or is_ca
    stocks_dir = stocks_dir_for_universe(universe_label)
    market_data_ok = True
    if is_non_india:
        _dl_script = "scripts/download_us_data.py" if is_us else "scripts/download_ca_data.py"
        with st.spinner(f"Fetching {stocks_dir.name} price data (first run only)..."):
            market_data_ok = ensure_stock_data_for_universe(universe_label)
        if not market_data_ok:
            st.warning(
                f"Price data (data/{stocks_dir.name}/) isn't available on this deployment yet -- "
                f"run `python {_dl_script}` (see README)."
            )
    allowed_symbols = None if universe_label.startswith("All") else cached_load_universe_symbols(universe_label)
    if allowed_symbols is not None:
        st.caption(
            f"Restricted to the current {len(allowed_symbols)} constituents of {universe_label}. "
            + (
                "Company names/sectors below come from the universe list itself."
                if is_non_india else
                "Company name/industry lookup below is still keyed off the Nifty 500 list, so a "
                "stock outside it (e.g. from Microcap 250) shows '-' for those two columns."
            )
        )

    st.header("Ranking parameters")
    sync_freq_widget("ranker_rebal_freq", ["Monthly", "Weekly"], universe_label)
    rebal_freq_label = st.radio(
        "Rebalancing frequency", ["Monthly", "Weekly"], index=0, key="ranker_rebal_freq",
        on_change=_save_freq_choice, args=("ranker_rebal_freq", universe_label),
        help="Weekly re-derives the ranking on a weekly price grid (lookback/skip in weeks, "
             "not months) and shows the ranking as of the latest complete WEEK instead of month."
    )
    is_weekly = rebal_freq_label == "Weekly"
    period_word = "week" if is_weekly else "month"
    price_freq = "W-FRI" if is_weekly else "ME"

    if is_weekly:
        sync_shared_widget("ranker_lookback_weeks", "flt_shared_lookback_weeks", 48)
        lookback_months = st.slider(
            "Trailing return lookback (weeks)", min_value=4, max_value=104, value=48, step=1,
            key="ranker_lookback_weeks", on_change=_save_shared_choice,
            args=("ranker_lookback_weeks", "flt_shared_lookback_weeks"),
            help="48 weeks is roughly an 11-month lookback expressed in weeks (the monthly mode's default lookback is 10 months)."
        )
        sync_shared_widget("ranker_skip_weeks", "flt_shared_skip_weeks", 4)
        skip_months = st.slider(
            "Skip period (weeks)", min_value=0, max_value=12, value=4, step=1,
            key="ranker_skip_weeks", on_change=_save_shared_choice,
            args=("ranker_skip_weeks", "flt_shared_skip_weeks"),
            help="Excludes the most recent N weeks from the lookback, to avoid short-term reversal effects."
        )
    else:
        sync_shared_widget("ranker_lookback_months", "flt_shared_lookback_months", 10)
        lookback_months = st.slider(
            "Trailing return lookback (months)", min_value=1, max_value=24, value=10, step=1,
            key="ranker_lookback_months", on_change=_save_shared_choice,
            args=("ranker_lookback_months", "flt_shared_lookback_months"),
        )
        sync_shared_widget("ranker_skip_months", "flt_shared_skip_months", 1)
        skip_months = st.slider(
            "Skip period (months)", min_value=0, max_value=3, value=1, step=1,
            key="ranker_skip_months", on_change=_save_shared_choice,
            args=("ranker_skip_months", "flt_shared_skip_months"),
            help="Excludes the most recent N months from the lookback, to avoid short-term reversal effects."
        )
    sync_min_price_widget("ranker_min_price", universe_label, default_min_price_for_universe(universe_label))
    min_price = st.number_input(
        f"Minimum price filter ({currency_for_universe(universe_label)})", min_value=0.0,
        value=default_min_price_for_universe(universe_label), step=5.0,  # Rs10 IN / $1 US+CA / $0 CDRs (see app.py)
        key="ranker_min_price", on_change=_save_min_price_choice,
        args=("ranker_min_price", universe_label),
    )

    st.header("Volatility & risk-adjusted ranking")
    sync_shared_widget("ranker_ranking_method", "flt_shared_ranking_method", "Absolute trailing return (default)")
    ranking_method_label = st.radio(
        "Ranking method", ["Absolute trailing return (default)", "Risk-adjusted (return / volatility)"],
        index=0, key="ranker_ranking_method", on_change=_save_shared_choice,
        args=("ranker_ranking_method", "flt_shared_ranking_method"),
        help="Risk-adjusted divides each stock's trailing return by its own trailing ANNUALIZED "
             "volatility (std dev of the same lookback window's returns x sqrt(12)) -- a "
             "Sharpe-like score, favoring smoother trends over merely bigger ones. Stocks with "
             "zero/undefined volatility are excluded, since the ratio wouldn't be meaningful."
    )
    use_risk_adjusted = ranking_method_label.startswith("Risk-adjusted")
    sync_shared_widget("ranker_vol_filter", "flt_shared_vol_filter", False)
    use_volatility_filter = st.checkbox(
        "Volatility filter", value=False, key="ranker_vol_filter",
        on_change=_save_shared_choice, args=("ranker_vol_filter", "flt_shared_vol_filter"),
        help="Excludes any stock whose trailing annualized volatility (same definition as above) "
             "exceeds the threshold below, before ranking -- independent of the ranking method "
             "chosen above."
    )
    max_volatility_pct = None
    if use_volatility_filter:
        sync_shared_widget("ranker_vol_pct", "flt_shared_vol_pct", 60.0)
        max_volatility_pct = st.slider(
            "Max annualized volatility (%)", min_value=10.0, max_value=200.0, value=60.0, step=5.0,
            key="ranker_vol_pct", on_change=_save_shared_choice,
            args=("ranker_vol_pct", "flt_shared_vol_pct"),
        )

    sync_shared_widget("ranker_sanity_filter", "flt_shared_sanity_filter", True)
    use_return_sanity_filter = st.checkbox(
        "Data sanity filter: exclude implausible trailing returns", value=True, key="ranker_sanity_filter",
        on_change=_save_shared_choice, args=("ranker_sanity_filter", "flt_shared_sanity_filter"),
        help="Excludes a stock whose RAW trailing return exceeds the threshold below -- see "
             "the Backtest page's identical control for why (110 of ~1,089 symbols have an "
             "implausible, almost certainly data-artifact price jump somewhere in their "
             "pre-2008 history). On by default."
    )
    max_trailing_return_pct = None
    if use_return_sanity_filter:
        sync_shared_widget("ranker_sanity_pct", "flt_shared_sanity_pct", 500.0)
        max_trailing_return_pct = st.slider(
            "Max trailing return (%)", min_value=100.0, max_value=2000.0, value=500.0, step=50.0,
            key="ranker_sanity_pct", on_change=_save_shared_choice,
            args=("ranker_sanity_pct", "flt_shared_sanity_pct"),
        )

    sync_shared_widget("ranker_52w_filter", "flt_shared_52w_filter", False)
    use_52w_high_filter = st.checkbox(
        "52-week high filter", value=False, key="ranker_52w_filter",
        on_change=_save_shared_choice, args=("ranker_52w_filter", "flt_shared_52w_filter"),
        help="Excludes a stock trading more than X% below its own trailing 52-week high -- see "
             "the Backtest page's identical control. Computed from real daily prices, not the "
             "monthly/weekly grid everything else here uses."
    )
    max_drawdown_from_52w_high_pct = None
    if use_52w_high_filter:
        sync_shared_widget("ranker_52w_pct", "flt_shared_52w_pct", 10.0)
        max_drawdown_from_52w_high_pct = st.slider(
            "Max drawdown from 52-week high (%)", min_value=0.0, max_value=50.0, value=10.0, step=1.0,
            key="ranker_52w_pct", on_change=_save_shared_choice,
            args=("ranker_52w_pct", "flt_shared_52w_pct"),
            help="0% = the stock must be AT OR ABOVE its prior 52-week high today (a genuine new high).",
        )

    # Balance-sheet debt screen (Canada 500 only -- see app.py).
    use_debt_filter = False
    max_debt_ratio_pct = None
    debt_metric = "Debt / Equity"
    debt_ratio_series = None
    if universe_label == "Canada 500":
        sync_shared_widget("ranker_debt_filter", "flt_shared_debt_filter", False)
        use_debt_filter = st.checkbox(
            "Debt-ratio filter (Canada 500)", value=False, key="ranker_debt_filter",
            on_change=_save_shared_choice, args=("ranker_debt_filter", "flt_shared_debt_filter"),
            help="Excludes TSX names whose latest-annual debt ratio is at/above the threshold "
                 "below, before ranking. CDRs/no-data names exempt (fail-open). See Backtest page. "
                 "Off by default in both Monthly and Weekly modes -- turn on to apply."
        )
        if use_debt_filter:
            sync_shared_widget("ranker_debt_metric", "flt_shared_debt_metric", "Debt / Equity")
            debt_metric = st.selectbox(
                "Debt metric", ["Debt / Assets", "Debt / Equity", "Liabilities / Assets"], index=1,
                key="ranker_debt_metric", on_change=_save_shared_choice,
                args=("ranker_debt_metric", "flt_shared_debt_metric"),
            )
            sync_shared_widget("ranker_debt_pct", "flt_shared_debt_pct", 20.0)
            max_debt_ratio_pct = st.number_input(
                "Max debt ratio (%)", min_value=0.0, value=20.0, step=1.0, key="ranker_debt_pct",
                on_change=_save_shared_choice, args=("ranker_debt_pct", "flt_shared_debt_pct"))
            debt_ratio_series = cached_load_ca_debt_ratios(debt_metric)

    sync_shared_widget("ranker_price_col", "flt_shared_price_col", "Adj Close")
    price_col = st.selectbox(
        "Price field", ["Adj Close", "Close"], index=0, key="ranker_price_col",
        on_change=_save_shared_choice, args=("ranker_price_col", "flt_shared_price_col"))
    top_n = st.number_input("Highlight top N (buy zone)", min_value=1, max_value=100, value=10, step=1)
    exit_rank = st.number_input(
        "Exit rank threshold", min_value=int(top_n), max_value=500, value=18, step=1,
        help="Ranks from N+1 up to this are a 'hold if already owned, don't buy new' zone -- "
             "matches a custom exit rule like 'exit when rank drops below 18'. Beyond this "
             "rank, a stock is firmly out."
    )

    st.header("Historical date")
    use_custom_date = st.checkbox(
        "Check a previous date instead of the latest", value=False,
        help="Shows the ranking as of a specific past rebalance date -- e.g. what a rebalance "
             "back then would have picked, or to see how a stock's rank has moved over time. "
             "Off by default -- shows the latest complete period, same as before."
    )
    custom_as_of_date = None
    if use_custom_date:
        custom_as_of_date = st.date_input(
            "As-of date", value=pd.Timestamp.today() - pd.DateOffset(months=6),
            min_value=pd.Timestamp("1998-01-01"),
            help=f"Snapped to the latest available {period_word}-end ON OR BEFORE this date -- "
                 f"if you pick a date that isn't exactly a {period_word}-end, it uses whatever "
                 f"period actually closed most recently before it. Without an explicit "
                 f"min_value, Streamlit's date picker defaults to roughly 10 years before the "
                 f"date above -- min_value=1998-01-01 matches this app's actual price history."
        )
if is_non_india and not market_data_ok:
    st.stop()

monthly_prices = cached_load_prices(price_col, price_freq, stocks_dir)
# Rank "as of" the last COMPLETED period, not the in-progress period's future
# calendar label (its ranking window/min-price would use partial current-period
# prices as if the period had ended) -- matches the Backtest page.
monthly_prices = drop_incomplete_periods(monthly_prices)
_daily_close = cached_load_daily_prices(price_col, stocks_dir)[0]
daily_prices_for_52w_high = _daily_close if use_52w_high_filter else None
if custom_as_of_date is not None:
    eligible_dates = monthly_prices.index[monthly_prices.index <= pd.Timestamp(custom_as_of_date)]
    if len(eligible_dates) == 0:
        st.warning(
            f"No price data available on or before {pd.Timestamp(custom_as_of_date).date()} -- "
            "pick a later date."
        )
        st.stop()
    as_of_date = eligible_dates.max()
else:
    as_of_date = monthly_prices.index.max()

universe_df = cached_load_current_universe()
name_by_symbol = dict(zip(universe_df["Symbol"], universe_df["Company Name"]))
industry_by_symbol = (
    dict(zip(universe_df["Symbol"], universe_df["Industry"])) if "Industry" in universe_df.columns else {}
)
if is_non_india:
    # Non-Indian universe files (get_us_universes.py / get_ca_universes.py)
    # carry their own company names/sectors -- the Nifty 500 list above knows
    # none of these tickers.
    us_df = cached_load_universe_df(universe_label)
    if "Company Name" in us_df.columns:
        name_by_symbol = dict(zip(us_df["Symbol"], us_df["Company Name"]))
    sector_col = next((c for c in us_df.columns if "Sector" in c), None)
    if sector_col is not None:
        industry_by_symbol = dict(zip(us_df["Symbol"], us_df[sector_col]))

ranked = compute_momentum_ranking(
    monthly_prices, None, as_of_date, lookback_months, skip_months, min_price, allowed_symbols,
    max_volatility_pct=max_volatility_pct, use_risk_adjusted=use_risk_adjusted,
    max_trailing_return_pct=max_trailing_return_pct,
    daily_prices_for_52w_high=daily_prices_for_52w_high,
    max_drawdown_from_52w_high_pct=max_drawdown_from_52w_high_pct,
            debt_ratio_series=debt_ratio_series, max_debt_ratio_pct=max_debt_ratio_pct,
)
used_fallback_date = False
if custom_as_of_date is None and (ranked is None or ranked.empty) and len(monthly_prices.index) > 1:
    # The very latest period can have sparse data if only some symbols'
    # price files have been refreshed since the calendar rolled over (each
    # symbol is downloaded independently, not all on the same schedule) --
    # fall back to the most recent earlier period that actually has enough
    # coverage for the selected Universe, rather than showing a blank page.
    # Only applies to the "latest" default -- a user-picked historical date
    # should get an honest "no data" message instead of a silent swap.
    for fallback_date in reversed(monthly_prices.index[:-1][-3:]):
        candidate = compute_momentum_ranking(
            monthly_prices, None, fallback_date, lookback_months, skip_months, min_price, allowed_symbols,
            max_volatility_pct=max_volatility_pct, use_risk_adjusted=use_risk_adjusted,
            max_trailing_return_pct=max_trailing_return_pct,
            daily_prices_for_52w_high=daily_prices_for_52w_high,
            max_drawdown_from_52w_high_pct=max_drawdown_from_52w_high_pct,
            debt_ratio_series=debt_ratio_series, max_debt_ratio_pct=max_debt_ratio_pct,
        )
        if candidate is not None and not candidate.empty:
            as_of_date = fallback_date
            ranked = candidate
            used_fallback_date = True
            break

# Header mirrors the Backtest page's Current-holdings caption: show the
# ACTUAL last trading day the prices printed on; in Weekly mode also show
# the Friday period-end label it belongs to (e.g. Thu data in the week
# ending Fri) -- otherwise Ranker/Backtest as-of dates look mismatched.
_past_daily = _daily_close.index[_daily_close.index <= as_of_date]
_actual_asof = _past_daily.max() if len(_past_daily) else as_of_date
_asof_text = (
    f"Ranking as of {_actual_asof.date()} ({_actual_asof.day_name()}; "
    f"week ending {as_of_date.date()} {as_of_date.day_name()})"
    if is_weekly else f"Ranking as of {_actual_asof.date()}"
)
st.subheader(_asof_text)
if used_fallback_date:
    st.caption(
        f"Note: the latest {period_word} in the dataset didn't have enough price data yet for "
        "this Universe (symbols are refreshed on independent schedules) -- fell back to the "
        f"most recent {period_word} that did."
    )
if custom_as_of_date is not None:
    st.info(
        f"Showing a **historical** ranking, as of **{as_of_date.date()}** -- snapped to the "
        f"latest {period_word}-end on or before your chosen {pd.Timestamp(custom_as_of_date).date()}. "
        "TrailingReturn/RiskAdjustedScore/Volatility/LastPrice are all genuinely as of that date. "
        "Company name/industry lookup is still the CURRENT company list, though -- a stock that's "
        "since been renamed or reclassified would show its current name/industry, not what it "
        "was back then."
    )
else:
    st.caption(
        f"This is the latest COMPLETE {period_word} in the downloaded data -- matches what your "
        f"next scheduled {period_word}-end rebalance would use. Source price data refreshes "
        "automatically every Saturday morning (see the note at the bottom of the page)."
    )

if ranked is None or ranked.empty:
    st.warning("Not enough price history to compute a ranking with these parameters.")
else:
    score_col = "RiskAdjustedScore" if use_risk_adjusted else "TrailingReturn"
    table = ranked.to_frame(score_col).reset_index()
    table.columns = ["Symbol", score_col]
    table.insert(0, "Rank", range(1, len(table) + 1))
    table["CompanyName"] = table["Symbol"].map(name_by_symbol).fillna("-")
    table["Industry"] = table["Symbol"].map(industry_by_symbol).fillna("-")
    table["LastPrice"] = table["Symbol"].map(monthly_prices.loc[as_of_date])
    _last_price_col = f"LastPrice ({currency_for_universe(universe_label)})"
    table = table.rename(columns={"LastPrice": _last_price_col})
    volatility = compute_trailing_volatility(monthly_prices, as_of_date, lookback_months, skip_months)
    table["Volatility"] = table["Symbol"].map(volatility) if volatility is not None else None

    def zone(rank: int) -> str:
        if rank <= top_n:
            return "Buy zone"
        elif rank <= exit_rank:
            return "Hold zone"
        return "Out"

    table["Zone"] = table["Rank"].apply(zone)

    n_buy = int((table["Zone"] == "Buy zone").sum())
    n_hold = int((table["Zone"] == "Hold zone").sum())
    st.markdown(
        f"**{n_buy}** stocks in the buy zone (rank 1-{top_n})  |  "
        f"**{n_hold}** in the hold zone (rank {top_n + 1}-{exit_rank})  |  "
        f"**{len(table)}** total ranked"
    )

    def highlight_zone(row: pd.Series) -> list:
        if row["Zone"] == "Buy zone":
            return ["background-color: rgba(46, 160, 67, 0.25)"] * len(row)
        elif row["Zone"] == "Hold zone":
            return ["background-color: rgba(210, 153, 34, 0.2)"] * len(row)
        return [""] * len(row)

    score_fmt = "{:.2f}" if use_risk_adjusted else "{:.2%}"
    st.dataframe(
        table[["Rank", "Symbol", "CompanyName", "Industry", score_col, "Volatility", _last_price_col, "Zone"]]
        .style.apply(highlight_zone, axis=1)
        .format({score_col: score_fmt, "Volatility": "{:.2%}", _last_price_col: "{:.2f}"}),
        hide_index=True, height=600, width="stretch",
    )

    st.download_button(
        "Download full ranking as CSV",
        table.to_csv(index=False).encode("utf-8"),
        file_name=f"{UNIVERSES.get(universe_label, 'all')}_ranking_{as_of_date.date()}.csv",
        mime="text/csv",
    )

st.divider()
st.caption(
    "Ranking formula: trailing lookback-period return, skipping the most recent skip periods, "
    "computed from period-end closes -- identical to the momentum backtest's selection rule "
    "(compute_momentum_ranking in backtest_engine.py), so this page and the backtest never "
    "drift out of sync with each other. Volatility (shown as its own column regardless of "
    "ranking method) is the annualized std dev of that SAME lookback window's period returns "
    "(x sqrt(12) for monthly mode) -- see compute_trailing_volatility. Risk-adjusted mode "
    "ranks/sorts by trailing return divided by this volatility instead of the raw return."
)
st.caption(
    "Data freshness: a GitHub Actions workflow (.github/workflows/weekly-data-refresh.yml) "
    "tops up the source price data and NSE universe/F&O lists every Saturday morning (IST) "
    "and updates the release asset the deployed app bootstraps from. The already-running app "
    "still needs a manual Reboot (Manage app -> Reboot app on Streamlit Cloud) to pick up a "
    "refresh, though -- it only re-fetches source data on a fresh start, not automatically."
)
