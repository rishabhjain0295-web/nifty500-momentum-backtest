"""
Generate (and optionally place) market orders for the momentum strategy
via a broker adapter -- see brokers/base.py and docs/KOTAK_NEO_PLAN.md.

Workflow (broker-agnostic): target = strategy holdings after the last
completed rebalance; current = broker.get_holdings(); prices = broker
quotes when live, else latest raw closes from the app's data; diff ->
order list (order_list_engine). Modes:
  --broker manual   (default): holdings from --holdings CSV (or flat),
                    prices from local closes, never places anything.
  --broker kotak_neo: live read (holdings/limits) from Kotak Neo using
                    NEO_* env credentials; still preview-only unless
                    --execute is passed (guarded, see plan).

Examples:
  python scripts/generate_order_list.py --universe "Nifty 500" --capital 1000000
  python scripts/generate_order_list.py --broker kotak_neo --universe "Nifty 500" --capital 1000000  # preview vs live holdings
  python scripts/generate_order_list.py --broker kotak_neo --execute ...  # static-IP host only!
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtest_engine import (  # noqa: E402
    default_min_price_for_universe,
    load_wide_daily_field,
    stocks_dir_for_universe,
)
from brokers import get_broker  # noqa: E402
from brokers.base import OrderRequest  # noqa: E402
from momentum_strategy import compute_holdings_history  # noqa: E402
from order_list_engine import build_order_list  # noqa: E402


def target_portfolio(universe: str, n_stocks: int, lookback: int, skip: int,
                     min_price: float | None, max_debt_ratio: float | None) -> tuple[pd.Timestamp, list[str]]:
    params = dict(
        universe=universe, rebal_freq="Monthly",
        lookback_months=lookback, skip_months=skip, hold_months=1,
        n_stocks=n_stocks,
        min_price=min_price if min_price is not None else default_min_price_for_universe(universe),
        price_col="Adj Close", use_membership_filter=True, weighting_mode="equal_monthly",
        use_exit_band=False, exit_band_pct=0.0, use_regime_filter=False,
        gold_entry_lookback=150, gold_exit_lookback=55,
        max_volatility_pct=None, use_risk_adjusted=False, max_trailing_return_pct=500.0,
        max_drawdown_from_52w_high_pct=None,
        max_debt_ratio_pct=(max_debt_ratio if max_debt_ratio is not None
                            else (20.0 if universe == "Canada 500" else None)),
        debt_metric="Debt / Equity",
    )
    history = compute_holdings_history(params)
    if not history:
        raise SystemExit("no holdings computed -- not enough eligible data for these parameters")
    asof, target = history[-1]
    if target == ["GOLD"]:
        raise SystemExit("strategy is in the gold defensive regime -- no stock order list to generate")
    return asof, target


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--broker", default="manual", help="manual | kotak_neo (see brokers/)")
    ap.add_argument("--universe", default="Nifty 500")
    ap.add_argument("--capital", type=float, default=1_000_000.0)
    ap.add_argument("--n-stocks", type=int, default=10)
    ap.add_argument("--lookback", type=int, default=10)
    ap.add_argument("--skip", type=int, default=1)
    ap.add_argument("--min-price", type=float, default=None)
    ap.add_argument("--max-debt-ratio", type=float, default=None,
                    help="Canada 500 debt/equity screen %% (default: 20 for Canada 500)")
    ap.add_argument("--holdings", default=None, help="manual broker: CSV with Symbol,Qty[,AvgPrice]")
    ap.add_argument("--exclude", default=None,
                    help="comma-separated symbols to never trade (do-not-trade tags; "
                         "merged with the persisted tag store, LIQUIDBEES default)")
    ap.add_argument("--execute", action="store_true",
                    help="place the orders for real (kotak_neo only; static-IP host required by SEBI rules)")
    ap.add_argument("--limit-touch", action="store_true",
                    help="with --execute: sequential limit-at-touch pricing (fresh quote per "
                         "order; buys at ask, sells at bid; stops batch on stale/missing quote) "
                         "instead of market orders")
    ap.add_argument("--out", default=str(ROOT / "data" / "order_list_latest.csv"))
    args = ap.parse_args()

    asof, target = target_portfolio(args.universe, args.n_stocks, args.lookback,
                                    args.skip, args.min_price, args.max_debt_ratio)

    # Local latest closes (fallback pricing + manual broker quotes).
    close_wide = load_wide_daily_field("Close", stocks_dir_for_universe(args.universe))
    last_close = close_wide.ffill().iloc[-1].dropna()
    local_quotes = {s: float(last_close[s]) for s in last_close.index}

    broker_kwargs = {}
    if args.broker == "manual":
        broker_kwargs = {"holdings_csv": args.holdings, "quotes": local_quotes}
    broker = get_broker(args.broker, **broker_kwargs)
    broker.connect()
    try:
        current_holdings = broker.get_holdings()
        # Do-not-trade tags: persisted store (LIQUIDBEES default) merged
        # with any --exclude symbols; tagged names never traded.
        from brokers.do_not_trade import load_do_not_trade

        _excluded = {str(s).strip().upper() for s in load_do_not_trade()}
        if getattr(args, "exclude", None):
            _excluded |= {s.strip().upper() for s in args.exclude.split(",") if s.strip()}
        _tagged_held = sorted(s for s in current_holdings if s.strip().upper() in _excluded)
        current = {s: h.qty for s, h in current_holdings.items() if s.strip().upper() not in _excluded}
        if _tagged_held:
            print(f"Do-not-trade (excluded from orders): {_tagged_held}")
        all_syms = sorted(set(target) | set(current))
        live_quotes = broker.get_quotes(all_syms)
        # Per-symbol merge (never all-or-nothing): live quote -> broker
        # holding closePrice -> local latest close. Held symbols outside
        # the local dataset (LIQUIDBEES etc.) price off the broker row.
        prices = {}
        for s in all_syms:
            p = live_quotes.get(s) or local_quotes.get(s)
            if not p:
                h = current_holdings.get(s)
                p = h.close_price if h is not None else None
            if p:
                prices[s] = float(p)
        try:
            limits = broker.get_limits()
        except Exception as e:
            print(f"Warning: could not fetch limits ({e}) -- continuing without cash display.")
            limits = None
        orders, unpriced_targets = build_order_list(
            target, current, prices, args.capital, return_unpriced=True,
            excluded_symbols=_excluded)  # type: ignore[arg-type]
        _unpriced_exits = sorted(s for s in current
                                 if s not in target and s not in prices)
        if unpriced_targets:
            print(f"Warning: no reference price for target symbols (excluded from orders): {unpriced_targets}")
        if _unpriced_exits:
            print(f"Note: held non-target symbols have no reference price; full-quantity "
                  f"market SELLs added with unknown est. value: {_unpriced_exits}")
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        orders.to_csv(out, index=False)
        buys = orders[orders["side"] == "BUY"]["est_value"].sum() if len(orders) else 0.0
        sells = orders[orders["side"] == "SELL"]["est_value"].sum() if len(orders) else 0.0
        print(f"Broker {broker.name} | Universe {args.universe}: target (as of {asof.date()}, {len(target)} names) {target}")
        print(f"Current: {len(current)} positions | limits cash: {limits.available_cash if limits else None}")
        print(f"Capital {args.capital:,.0f}: {len(orders)} orders -> buys {buys:,.0f}, sells {sells:,.0f}, "
              f"net cash needed {buys - sells:,.0f} -> {out}")
        if len(orders):
            print(orders.to_string(index=False))
        if args.execute:
            if args.broker == "manual":
                raise SystemExit("--execute requires a live broker (manual never sends orders)")
            import time as _time
            # Kotak ig/tag is a client order id: must be unique per order
            # within a session (reuse -> stCode 32, verified live).
            _reqs = [OrderRequest(symbol=r.symbol, side=r.side, qty=int(r.qty),
                                  tag=f"trador-{r.symbol.lower()}-{r.side.lower()[0]}-{_time.time_ns()}")
                     for r in orders.itertuples()]
            if getattr(args, "limit_touch", False):
                _ref = {r.symbol: float(r.est_price) for r in orders.itertuples() if float(r.est_price) > 0}
                _results = broker.place_limit_orders_at_touch(_reqs, reference_prices=_ref, tag="trador")
            else:
                _results = [broker.place_market_order(q) for q in _reqs]
            for res in _results:
                r = res.request
                _px = f" @ {r.price:.2f}" if r.price else ""
                print(f"{r.side} {r.symbol} x{r.qty}{_px}: ok={res.ok} order_id={res.order_id} {res.message}")
        elif orders is not None and len(orders):
            print("Preview only. Re-run with --execute (static-IP host) to place.")
    finally:
        broker.logout()


if __name__ == "__main__":
    main()
