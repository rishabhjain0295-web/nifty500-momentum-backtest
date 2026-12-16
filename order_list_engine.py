"""
Offline market order-list generation for Kotak Neo (Phase 1 -- see
docs/KOTAK_NEO_PLAN.md). Pure pandas logic, no network, no credentials:
diff a target portfolio (the momentum strategy's holdings after the last
completed rebalance) against current holdings and size the BUY/SELL
market orders (CNC, DAY) needed to move from one to the other, priced at
the latest available raw close per symbol.

Sizing: equal weight (target value = capital / n_target per name);
target quantity = floor(target_value / price) -- never spend more than
the equal-weight slice. Orders with zero delta are omitted. Est. values
let the caller check sells-fund-buys before placing anything live.
"""
from __future__ import annotations

import pandas as pd


def build_order_list(
    target_symbols: list[str],
    current_holdings: dict[str, int],
    price_by_symbol: dict[str, float],
    capital: float,
) -> pd.DataFrame:
    """One row per required market order to go from current -> target.

    target_symbols: desired holdings (equal-weighted).
    current_holdings: {symbol: qty currently held} (missing = 0).
    price_by_symbol: latest reference price per symbol (all target + held
        symbols must have one; missing prices raise rather than silently
        sizing at 0).
    capital: portfolio value to allocate across targets at target prices.
    """
    if not target_symbols:
        return pd.DataFrame(columns=["symbol", "trading_symbol", "side", "qty",
                                     "est_price", "est_value", "reason"])
    missing = [s for s in set(target_symbols) | set(current_holdings) if not (price_by_symbol.get(s) or 0) > 0]
    if missing:
        raise ValueError(f"No usable reference price for: {sorted(missing)}")

    per_name_value = capital / len(target_symbols)
    rows = []
    for sym in sorted(set(target_symbols) | set(current_holdings)):
        price = float(price_by_symbol[sym])
        held = int(current_holdings.get(sym, 0))
        target_qty = int(per_name_value // price) if sym in target_symbols else 0
        delta = target_qty - held
        if delta == 0:
            continue
        side = "BUY" if delta > 0 else "SELL"
        qty = abs(delta)
        if sym not in current_holdings or held == 0:
            reason = "NEW" if side == "BUY" else "EXIT"
        elif side == "SELL" and target_qty == 0:
            reason = "EXIT"
        elif side == "BUY":
            reason = "INCREASE"
        else:
            reason = "DECREASE"
        rows.append({
            "symbol": sym,
            # Kotak Neo trading symbol convention (scrip master): <SYM>-EQ
            "trading_symbol": f"{sym}-EQ",
            "side": side,
            "qty": qty,
            "est_price": round(price, 2),
            "est_value": round(qty * price, 2),
            "reason": reason,
        })
    df = pd.DataFrame(rows, columns=["symbol", "trading_symbol", "side", "qty",
                                     "est_price", "est_value", "reason"])
    # Sells first (they fund the buys), then buys, each by value descending.
    if not df.empty:
        df = (df.assign(_sell=(df["side"] == "SELL").astype(int))
              .sort_values(["_sell", "est_value"], ascending=[False, False])
              .drop(columns="_sell").reset_index(drop=True))
    return df
