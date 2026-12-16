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
    ap.add_argument("--execute", action="store_true",
                    help="place the orders for real (kotak_neo only; static-IP host required by SEBI rules)")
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
        current = {s: h.qty for s, h in current_holdings.items()}
        all_syms = sorted(set(target) | set(current))
        live_quotes = broker.get_quotes(all_syms)
        prices = {s: live_quotes.get(s) or local_quotes.get(s) for s in all_syms}
        limits = broker.get_limits()
        orders = build_order_list(target, current, prices, args.capital)  # type: ignore[arg-type]
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        orders.to_csv(out, index=False)
        buys = orders[orders["side"] == "BUY"]["est_value"].sum() if len(orders) else 0.0
        sells = orders[orders["side"] == "SELL"]["est_value"].sum() if len(orders) else 0.0
        print(f"Broker {broker.name} | Universe {args.universe}: target (as of {asof.date()}, {len(target)} names) {target}")
        print(f"Current: {len(current)} positions | limits cash: {limits.available_cash}")
        print(f"Capital {args.capital:,.0f}: {len(orders)} orders -> buys {buys:,.0f}, sells {sells:,.0f}, "
              f"net cash needed {buys - sells:,.0f} -> {out}")
        if len(orders):
            print(orders.to_string(index=False))
        if args.execute:
            if args.broker == "manual":
                raise SystemExit("--execute requires a live broker (manual never sends orders)")
            for r in orders.itertuples():
                res = broker.place_market_order(OrderRequest(
                    symbol=r.symbol, side=r.side, qty=int(r.qty)))
                print(f"{r.side} {r.symbol} x{r.qty}: ok={res.ok} order_id={res.order_id} {res.message}")
        elif orders is not None and len(orders):
            print("Preview only. Re-run with --execute (static-IP host) to place.")
    finally:
        broker.logout()


if __name__ == "__main__":
    main()
