"""
Generate a Kotak Neo market order list (Phase 1, offline -- see
docs/KOTAK_NEO_PLAN.md). No credentials, no live trading calls.

Target portfolio = the momentum strategy's holdings after its last
completed rebalance for the chosen universe (same logic as the Backtest
page via momentum_strategy.compute_holdings_history), sized equally over
--capital at each symbol's latest raw close. Current holdings come from
an optional CSV (Symbol,Qty columns, e.g. exported from Neo); without one
the list is "buy everything from flat".

Usage:
    python scripts/generate_order_list.py --universe "Nifty 500" --capital 1000000
    python scripts/generate_order_list.py --universe "Canada 500" --capital 50000 \
        --holdings my_holdings.csv --out orders.csv
"""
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
from momentum_strategy import compute_holdings_history  # noqa: E402
from order_list_engine import build_order_list  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--universe", default="Nifty 500")
    ap.add_argument("--capital", type=float, default=1_000_000.0)
    ap.add_argument("--n-stocks", type=int, default=10)
    ap.add_argument("--lookback", type=int, default=10)
    ap.add_argument("--skip", type=int, default=1)
    ap.add_argument("--min-price", type=float, default=None,
                    help="default: per-universe default (Rs10 / $1 / $0 CDRs)")
    ap.add_argument("--max-debt-ratio", type=float, default=None,
                    help="Canada 500 debt/equity screen threshold %% (default: 20 for Canada 500, off otherwise)")
    ap.add_argument("--holdings", default=None,
                    help="CSV with Symbol,Qty columns for current holdings (default: flat)")
    ap.add_argument("--out", default=str(ROOT / "data" / "order_list_latest.csv"))
    args = ap.parse_args()

    params = dict(
        universe=args.universe, rebal_freq="Monthly",
        lookback_months=args.lookback, skip_months=args.skip, hold_months=1,
        n_stocks=args.n_stocks,
        min_price=args.min_price if args.min_price is not None else default_min_price_for_universe(args.universe),
        price_col="Adj Close",
        # PIT membership only ever applies to Nifty 500 (forced off downstream otherwise)
        use_membership_filter=True, weighting_mode="equal_monthly",
        use_exit_band=False, exit_band_pct=0.0,
        use_regime_filter=False, gold_entry_lookback=150, gold_exit_lookback=55,
        max_volatility_pct=None, use_risk_adjusted=False, max_trailing_return_pct=500.0,
        max_drawdown_from_52w_high_pct=None,
        max_debt_ratio_pct=(args.max_debt_ratio if args.max_debt_ratio is not None
                            else (20.0 if args.universe == "Canada 500" else None)),
        debt_metric="Debt / Equity",
    )
    history = compute_holdings_history(params)
    if not history:
        raise SystemExit("no holdings computed -- not enough eligible data for these parameters")
    asof, target = history[-1]
    if target == ["GOLD"]:
        raise SystemExit("strategy is in the gold defensive regime -- no stock order list to generate")

    current: dict[str, int] = {}
    if args.holdings:
        h = pd.read_csv(args.holdings, dtype={"Symbol": str}, keep_default_na=False)
        current = {str(r.Symbol).strip(): int(r.Qty) for r in h.itertuples() if str(r.Symbol).strip()}

    # Latest raw close per symbol (the market-order reference price).
    close_wide = load_wide_daily_field("Close", stocks_dir_for_universe(args.universe))
    last_close = close_wide.ffill().iloc[-1].dropna()
    prices = {s: float(last_close[s]) for s in set(target) | set(current) if s in last_close.index}

    orders = build_order_list(target, current, prices, args.capital)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    orders.to_csv(out, index=False)
    buys = orders[orders["side"] == "BUY"]["est_value"].sum() if len(orders) else 0.0
    sells = orders[orders["side"] == "SELL"]["est_value"].sum() if len(orders) else 0.0
    print(f"Universe {args.universe}: target (as of {asof.date()}, {len(target)} names) {target}")
    print(f"Capital {args.capital:,.0f}: {len(orders)} orders -> buys {buys:,.0f}, sells {sells:,.0f}, "
          f"net cash needed {buys - sells:,.0f}")
    print(f"Saved -> {out}")
    if len(orders):
        print(orders.to_string(index=False))


if __name__ == "__main__":
    main()
