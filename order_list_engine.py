"""
Offline market order-list generation for Kotak Neo (Phase 1 -- see
docs/KOTAK_NEO_PLAN.md). Pure pandas logic, no network, no credentials:
diff a target portfolio (the momentum strategy's holdings after the last
completed rebalance) against current holdings and size the BUY/SELL
market orders (CNC, DAY) needed to move from one to the other, priced at
the latest available raw close per symbol.

Sizing: equal weight (target value = capital / n_priced_targets per name
-- i.e. the equal weight is computed AFTER upstream filters (universe /
debt screen / min-price) have reduced the eligible set, so surviving
names absorb the full capital equally); target quantity =
floor(target_value / price) -- never spend more than the equal-weight
slice. Orders with zero delta are omitted. Est. values let the caller
check sells-fund-buys before placing anything live.

`weightage_pct` per row = the symbol's TARGET portfolio weight after the
order (target_qty * price / capital * 100): ~100/n_priced_targets for
buys/new names (slightly under due to floor sizing), the reduced target
weight for decreases, and 0.00 for full exits.
"""
from __future__ import annotations

import pandas as pd


def build_order_list(
    target_symbols: list[str],
    current_holdings: dict[str, int],
    price_by_symbol: dict[str, float],
    capital: float,
    *,
    return_unpriced: bool = False,
    excluded_symbols: set[str] | frozenset[str] | None = None,
    fractional: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, list[str]]:
    """One row per required market order to go from current -> target.

    target_symbols: desired holdings (equal-weighted).
    current_holdings: {symbol: qty currently held} (missing = 0).
    price_by_symbol: latest reference price per symbol.
    capital: portfolio value to allocate across targets at target prices.

    Unpriced symbols (no usable price -- e.g. existing holdings outside
    the strategy's local price dataset such as LIQUIDBEES or recent
    listings) never abort the whole list:
      * a held, non-target symbol with no price gets a priced-as-unknown
        SELL of the full held quantity (market orders need no price --
        est_price/est_value are 0 and reason suffix is '-UNPRICED'), so
        the exit is visible and executable;
      * a *target* symbol with no price cannot be sized, so it is
        excluded from the orders and reported via `return_unpriced`
        (second return value) for the caller to surface as a warning.
        Equal-weight slices are computed over the priced targets only.

    `excluded_symbols` (user-tagged "do not trade", e.g. LIQUIDBEES):
    removed from BOTH sides before diffing -- no exit sells are generated
    for them and their held quantity never offsets a target buy. If a
    tagged symbol is in the target, it is dropped from the target too
    (target slices are computed over the remaining priced targets).

    `fractional=True` (Wealthsimple-via-SnapTrade only): sizes target
    quantities as exact fractions (target_value / price, rounded to 4dp
    like broker-reported units) and diffs against exact fractional units
    held, instead of whole-share floors. Whole-share mode remains the
    default for every other broker.
    """
    cols = ["symbol", "trading_symbol", "side", "qty",
            "est_price", "est_value", "weightage_pct", "reason"]
    _excluded = {str(s).strip().upper() for s in (excluded_symbols or ())}
    if _excluded:
        target_symbols = [s for s in target_symbols if str(s).strip().upper() not in _excluded]
        current_holdings = {s: q for s, q in current_holdings.items()
                            if str(s).strip().upper() not in _excluded}
    if not target_symbols:
        empty = pd.DataFrame(columns=cols)
        return (empty, []) if return_unpriced else empty

    target_set = set(target_symbols)
    held_set = set(current_holdings)
    unpriced_targets = sorted(s for s in target_set
                              if not (price_by_symbol.get(s) or 0) > 0)
    priced_targets = [s for s in target_symbols if s not in unpriced_targets]
    if not priced_targets and not (held_set - target_set):
        msg = f"No usable reference price for target symbols: {unpriced_targets}"
        if return_unpriced:
            raise ValueError(msg)
        raise ValueError(msg)
    if not priced_targets:
        # Nothing priced to buy, but exits of unpriced holdings are still known.
        priced_targets = []

    # Equal-weight slices over PRICED targets only (unpriced targets are
    # excluded + reported, never silently sized at 0).
    per_name_value = capital / len(priced_targets) if priced_targets else 0.0
    priced_set = set(priced_targets)
    rows = []
    for sym in sorted(target_set | held_set):
        held = (round(float(current_holdings.get(sym, 0) or 0), 4) if fractional
                else int(current_holdings.get(sym, 0)))
        raw_price = price_by_symbol.get(sym)
        has_price = bool(raw_price and float(raw_price) > 0)
        if sym in priced_set:
            price = float(raw_price)  # type: ignore[arg-type]
            target_qty = (round(per_name_value / price, 4) if fractional
                          else int(per_name_value // price))
            delta = round(target_qty - held, 4) if fractional else target_qty - held
            if delta == 0:
                continue
            side = "BUY" if delta > 0 else "SELL"
            qty = abs(delta)
            if held == 0:
                reason = "NEW" if side == "BUY" else "EXIT"
            elif side == "SELL" and target_qty == 0:
                reason = "EXIT"
            elif side == "BUY":
                reason = "INCREASE"
            else:
                reason = "DECREASE"
            est_price, est_value = round(price, 2), round(qty * price, 2)
        elif sym in target_set:
            # Unpriced target: cannot size a buy. If held, leave it alone
            # (no order is better than a guessed quantity); reported via
            # return_unpriced for the caller to warn about.
            continue
        else:
            # Held, non-target: exit the full held quantity. Priced when a
            # reference price exists (previous behaviour forced est 0.0 and
            # EXIT-UNPRICED even for priced names -- summary totals were
            # understated); truly unpriced exits keep est 0.0 + suffix.
            if held == 0:
                continue
            side, qty = "SELL", held
            if has_price:
                _p = float(raw_price)  # type: ignore[arg-type]
                reason = "EXIT"
                est_price, est_value = round(_p, 2), round(qty * _p, 2)
            else:
                reason = "EXIT-UNPRICED"
                est_price, est_value = 0.0, 0.0
        if sym in priced_set:
            _tq = (round(per_name_value / float(raw_price), 4) if fractional
                   else int(per_name_value // float(raw_price)))  # type: ignore[arg-type]
            weightage_pct = round(_tq * float(raw_price) / capital * 100.0, 2) if capital else 0.0
        else:
            weightage_pct = 0.0  # full exit (or unpriced exit): target weight zero
        rows.append({
            "symbol": sym,
            # Kotak Neo trading symbol convention (scrip master): <SYM>-EQ
            "trading_symbol": f"{sym}-EQ",
            "side": side,
            "qty": qty,
            "est_price": est_price,
            "est_value": est_value,
            "weightage_pct": weightage_pct,
            "reason": reason,
        })
    df = pd.DataFrame(rows, columns=cols)
    # Sells first (they fund the buys), then buys, each by value descending.
    if not df.empty:
        df = (df.assign(_sell=(df["side"] == "SELL").astype(int))
              .sort_values(["_sell", "est_value"], ascending=[False, False])
              .drop(columns="_sell").reset_index(drop=True))
    return (df, unpriced_targets) if return_unpriced else df
