"""
Broker abstraction for Indian exchanges (NSE/BSE) -- the interface every
broker adapter implements, so the order-list/target-diff workflow never
depends on a specific broker's API shape. Strategy code talks only to
this protocol; adding Zerodha/Upstox/etc. later means writing one more
adapter class, no strategy changes.

Conventions (broker-neutral):
- Symbols are bare NSE symbols (RELIANCE); adapters map to their own
  trading-symbol format internally.
- Quantities are share counts (int); prices are floats in INR.
- CNC delivery unless overridden, matching the monthly-rebalance use
  case. Limit placement is sequential ("at touch"): fetch a fresh quote
  per order immediately before sending, price buys at the best ask and
  sells at the best bid (rounded to the 0.05 tick in the aggressive
  direction), and stop the batch if the quote is stale or missing so a
  local-close fallback price is never traded blindly. Full rebalances
  run sells-first: buys are sent only after sell fills confirm, so
  realised sell proceeds (incl. profit on holdings sold) fund the buys.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class Holding:
    symbol: str
    qty: int
    avg_price: float | None = None
    # User-tagged "do not trade" (e.g. LIQUIDBEES held as cash sweep, or
    # long-term holdings outside the strategy): excluded from order-list
    # diffs entirely -- no exit sells, and quantities don't offset buys.
    do_not_trade: bool = False
    # Broker-reported latest/closing price for the held symbol when the
    # payload carries one (Kotak holdings: closingPrice). Used only as a
    # pricing fallback for held names outside a strategy's local dataset
    # (e.g. LIQUIDBEES, recent listings) -- never for target sizing.
    close_price: float | None = None
    # Exact broker-reported units incl. fractional shares (SnapTrade
    # positions report e.g. 5.4531 units), when the broker carries them.
    # `qty` above stays the whole-share count used for order diffs;
    # `units` is for valuation/display so totals match the broker
    # (qty x price understates by every fractional remainder).
    units: float | None = None


@dataclass
class Quote:
    """Live top-of-book for one symbol (prices in INR)."""
    symbol: str
    ltp: float | None = None
    bid: float | None = None    # best buyer price (what a SELL can hit)
    ask: float | None = None    # best seller price (what a BUY must pay)
    tick_size: float = 0.05


@dataclass
class OrderRequest:
    symbol: str                 # bare symbol, e.g. "RELIANCE"
    side: str                   # "BUY" | "SELL"
    qty: float                  # whole shares, or fractional units where the
                                # broker supports them (SnapTrade/Wealthsimple)
    exch: str = "nse_cm"        # broker-neutral segment codes; IN adapters map as needed
    product: str = "CNC"
    order_type: str = "MKT"     # "MKT" | "L" (limit; price required)
    price: float | None = None  # limit price (required for order_type="L")
    validity: str = "DAY"
    tag: str | None = None      # caller-supplied idempotency/tracking tag


@dataclass
class OrderResult:
    request: OrderRequest
    ok: bool
    order_id: str | None = None
    message: str = ""
    raw: dict = field(default_factory=dict)


@dataclass
class Limits:
    available_cash: float | None = None   # spendable cash in INR (Net for Kotak)
    raw: dict = field(default_factory=dict)


@runtime_checkable
class BrokerClient(Protocol):
    """Minimum surface the strategy/order-list workflow needs."""
    name: str

    def connect(self) -> None: ...
    def logout(self) -> None: ...
    def get_holdings(self) -> dict[str, Holding]: ...
    def get_limits(self) -> Limits: ...
    def get_quotes(self, symbols: list[str]) -> dict[str, float]: ...
    def get_quote_detail(self, symbol: str) -> Quote | None: ...
    def place_market_order(self, req: OrderRequest) -> OrderResult: ...
    def place_order(self, req: OrderRequest) -> OrderResult: ...
