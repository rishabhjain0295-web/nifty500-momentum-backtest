"""
Manual/offline broker adapter: holdings from a CSV (Symbol,Qty[,AvgPrice]),
quotes from the app's own latest closes, placement = no-op that records
the intended order (OrderResult.ok=False, message explains nothing was
sent). This is the default adapter for the public deployment -- identical
workflow to a live broker, zero credentials. Later brokers (Zerodha,
Upstox, ...) implement the same brokers.base.BrokerClient protocol.
"""
from __future__ import annotations

import pandas as pd

from brokers.base import Holding, Limits, OrderRequest, OrderResult


class ManualBrokerClient:
    name = "manual"

    def __init__(self, holdings_csv: str | None = None, quotes: dict[str, float] | None = None):
        self.holdings_csv = holdings_csv
        self.quotes = quotes or {}

    def connect(self) -> None:
        pass

    def logout(self) -> None:
        pass

    def get_holdings(self) -> dict[str, Holding]:
        if not self.holdings_csv:
            return {}
        df = pd.read_csv(self.holdings_csv, dtype={"Symbol": str}, keep_default_na=False)
        out = {}
        for r in df.itertuples():
            sym = str(r.Symbol).strip()
            qty = int(r.Qty)
            if sym and qty:
                avg = getattr(r, "AvgPrice", None)
                close = getattr(r, "ClosePrice", None)
                out[sym] = Holding(
                    sym, qty,
                    float(avg) if avg not in (None, "") else None,
                    float(close) if close not in (None, "") else None,
                )
        return out

    def get_limits(self) -> Limits:
        return Limits(available_cash=None, raw={"note": "manual adapter: no live limits"})

    def get_quotes(self, symbols: list[str]) -> dict[str, float]:
        return {s: self.quotes[s] for s in symbols if s in self.quotes}

    def place_market_order(self, req: OrderRequest) -> OrderResult:
        return OrderResult(req, False, None,
                           "manual adapter: order NOT sent (generate the list and place it in the broker app)")
