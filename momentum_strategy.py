"""
Shared logic for turning a SAVED "Momentum Backtest" strategy's
parameters (see app.py's "Saved Strategies" sidebar section) into
holdings history and discrete entry/exit events -- used by both the
interactive app and the weekly recompute job
(scripts/update_saved_strategies.py). Kept Streamlit-free so the weekly
job (a plain script, no Streamlit runtime) can import it directly.

Only the CORE parameters that determine which stocks are held go here --
not display-only conveniences (log-scale toggle, mutual fund comparison
line) or overlays that don't cleanly map to discrete symbol-level
entry/exit events (stoploss, T+1 execution lag, MTF leverage, costs/
taxes). Same scoping principle the private portal's Saved Strategies
page already uses.
"""
import pandas as pd

from backtest_engine import (
    benchmark_file_for_universe,
    drop_incomplete_periods,
    is_ca_universe,
    is_merged_universe,
    is_non_india_universe,
    is_us_universe,
    load_benchmark,
    load_ca_debt_ratios,
    load_ebitda_wide,
    load_in_debt_ratios,
    load_gold_series,
    load_membership_matrix,
    load_prices,
    load_universe_symbols,
    load_wide_daily_field,
    run_backtest,
    stocks_dir_for_universe,
)

SAVEABLE_PARAM_KEYS = [
    "universe", "rebal_freq", "lookback_months", "skip_months", "hold_months",
    "n_stocks", "min_price", "price_col", "use_membership_filter", "weighting_mode",
    "use_exit_band", "exit_band_pct", "use_regime_filter", "gold_entry_lookback",
    "gold_exit_lookback", "max_volatility_pct", "use_risk_adjusted", "max_trailing_return_pct",
    "max_drawdown_from_52w_high_pct", "max_debt_ratio_pct", "debt_metric",
    "min_ebitda_qoq_growth_pct",
]


def compute_holdings_history(parameters: dict) -> list[tuple[pd.Timestamp, list[str]]]:
    """Runs run_backtest with the given saved parameters and returns just
    its holdings_history -- (rebalance_date, holdings) pairs. Mirrors
    app.py's own parameter-to-call mapping exactly, so a saved strategy's
    computed entries/exits never drift from what the interactive
    Backtest page would show for the same inputs."""
    is_weekly = parameters.get("rebal_freq") == "Weekly"
    price_freq = "W-FRI" if is_weekly else "ME"

    universe = parameters["universe"]
    is_us = is_non_india_universe(universe)
    stocks_dir = stocks_dir_for_universe(universe)
    monthly_prices = drop_incomplete_periods(load_prices(parameters["price_col"], price_freq, stocks_dir))
    # The point-in-time calendar is Nifty 500-only -- never apply it to US
    # universes (their snapshot restriction is allowed_symbols below), even
    # if a saved config has the toggle on.
    membership = (
        load_membership_matrix(monthly_prices.index, monthly_prices.columns)
        if parameters.get("use_membership_filter") and not is_us and universe == "Nifty 500" else None
    )
    allowed_symbols = (
        None if universe == "Nifty 500"
        else load_universe_symbols(universe)
    )
    bench_px = load_benchmark(parameters["price_col"], price_freq, benchmark_file_for_universe(universe))
    # GOLDBEES regime vs the Nifty 500 is India-only (disabled in the UI for
    # US universes; forced off here too, in case a saved config predates that).
    use_regime_filter = bool(parameters.get("use_regime_filter")) and not is_us
    gold_px = load_gold_series(parameters["price_col"]) if use_regime_filter else None
    max_dd_52w = parameters.get("max_drawdown_from_52w_high_pct")
    daily_prices_for_52w_high = (
        load_wide_daily_field(parameters["price_col"], stocks_dir) if max_dd_52w is not None else None
    )

    # Balance-sheet debt screen (only if the saved config has it on;
    # configs saved before this filter existed have no keys -> no filter,
    # preserving their reproducibility). All non-US universes: CA file for
    # Canada, IN file for India, combined prefixed series for merged.
    max_debt_ratio_pct = (
        parameters.get("max_debt_ratio_pct") if not is_us_universe(universe) else None)
    debt_ratio_series = None
    if max_debt_ratio_pct is not None:
        _metric = parameters.get("debt_metric") or "Debt / Equity"
        if is_merged_universe(universe):
            _ca_r = load_ca_debt_ratios(_metric).rename(index=lambda s: f"CA_{s}")
            _in_r = load_in_debt_ratios(_metric).rename(index=lambda s: f"IN_{s}")
            debt_ratio_series = pd.concat([_ca_r, _in_r])
        elif is_ca_universe(universe):
            debt_ratio_series = load_ca_debt_ratios(_metric)
        else:
            debt_ratio_series = load_in_debt_ratios(_metric)

    # EBITDA QoQ growth screen (IN/CA data only; configs saved before this
    # filter existed have no key -> no filter, preserving reproducibility).
    min_ebitda_qoq_growth_pct = (
        parameters.get("min_ebitda_qoq_growth_pct") if not is_us_universe(universe) else None)
    ebitda_wide = None
    if min_ebitda_qoq_growth_pct is not None:
        _ew = load_ebitda_wide()
        if not _ew.empty:
            if is_merged_universe(universe):
                ebitda_wide = _ew
            elif is_ca_universe(universe):
                ebitda_wide = _ew[[c for c in _ew.columns if c.startswith("CA_")]].rename(
                    columns=lambda c: c[3:])
            else:
                ebitda_wide = _ew[[c for c in _ew.columns if c.startswith("IN_")]].rename(
                    columns=lambda c: c[3:])

    _, holdings_history = run_backtest(
        monthly_prices, membership,
        parameters["lookback_months"], parameters["skip_months"], parameters["hold_months"],
        parameters["n_stocks"], parameters["min_price"],
        parameters.get("use_exit_band", False), parameters.get("exit_band_pct", 0.0),
        use_regime_filter, bench_px, gold_px,
        parameters.get("gold_entry_lookback", 150), parameters.get("gold_exit_lookback", 55),
        parameters.get("weighting_mode", "equal_monthly"), allowed_symbols,
        max_volatility_pct=parameters.get("max_volatility_pct"),
        use_risk_adjusted=parameters.get("use_risk_adjusted", False),
        max_trailing_return_pct=parameters.get("max_trailing_return_pct"),
        daily_prices_for_52w_high=daily_prices_for_52w_high,
        max_drawdown_from_52w_high_pct=max_dd_52w,
        debt_ratio_series=debt_ratio_series,
        max_debt_ratio_pct=max_debt_ratio_pct,
        ebitda_wide=ebitda_wide,
        min_ebitda_qoq_growth_pct=min_ebitda_qoq_growth_pct,
    )
    # Drop the in-progress period's rebalance, if present: its date is the
    # resample calendar period-end label (e.g. Dec-31) which lies in the
    # future until that period completes -- saved strategies' "current
    # positions" and entry/exit events must reflect completed rebalances
    # only, matching what app.py's All Trades / Current Holdings show.
    today_ts = pd.Timestamp.today().normalize()
    complete = [(d, h) for d, h in holdings_history if d <= today_ts]
    return complete or holdings_history


def holdings_history_to_events(holdings_history, since_date: pd.Timestamp) -> list[dict]:
    """Diffs consecutive holdings snapshots into discrete (date, symbol,
    action) entry/exit events, restricted to transitions on/after
    since_date -- the inverse of what the private portal's execution
    engine does when it diffs a target portfolio against current
    holdings, applied here across a full historical holdings_history
    instead of just the latest step."""
    events = []
    prev: set[str] = set()
    for date, holdings in holdings_history:
        curr = set(holdings) if holdings != ["GOLD"] else set()
        if date >= since_date:
            for sym in curr - prev:
                events.append({"date": date.date(), "symbol": sym, "action": "entry"})
            for sym in prev - curr:
                events.append({"date": date.date(), "symbol": sym, "action": "exit"})
        prev = curr
    return events


def current_positions(holdings_history) -> list[dict]:
    """The latest holdings, each with the date it actually entered its
    CURRENT unbroken streak (walks backwards through holdings_history
    until a symbol is missing from an earlier snapshot) -- not just the
    most recent rebalance's date, which would understate how long a
    long-held survivor has actually been in the portfolio."""
    if not holdings_history:
        return []
    last_date, last_holdings = holdings_history[-1]
    if last_holdings == ["GOLD"]:
        return [{"symbol": "GOLD", "entry_date": last_date.date()}]

    entry_date = {sym: last_date for sym in last_holdings}
    active = set(last_holdings)
    for date, holdings in reversed(holdings_history[:-1]):
        if not active:
            break
        h = set(holdings) if holdings != ["GOLD"] else set()
        for sym in list(active):
            if sym in h:
                entry_date[sym] = date
            else:
                active.discard(sym)
    return [{"symbol": sym, "entry_date": d.date()} for sym, d in entry_date.items()]
