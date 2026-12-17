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
- Market orders only for now (CNC delivery unless overridden), matching
  the monthly-rebalance use case. Limit/stop support can extend the
  protocol later without breaking existing adapters.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class Holding:
    symbol: str
    qty: int
    avg_price: float | None = None
    # Broker-reported latest/closing price for the held symbol when the
    # payload carries one (Kotak holdings: closingPrice). Used only as a
    # pricing fallback for held names outside a strategy's local dataset
    # (e.g. LIQUIDBEES, recent listings) -- never for target sizing.
    close_price: float | None = None


@dataclass
class OrderRequest:
    symbol: str                 # bare symbol, e.g. "RELIANCE"
    side: str                   # "BUY" | "SELL"
    qty: int
    exch: str = "nse_cm"        # broker-neutral segment codes; IN adapters map as needed
    product: str = "CNC"
    order_type: str = "MKT"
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
    def place_market_order(self, req: OrderRequest) -> OrderResult: ...
