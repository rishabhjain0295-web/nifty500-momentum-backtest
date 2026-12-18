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

from brokers.base import Holding, Limits, OrderRequest, OrderResult, Quote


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
        from brokers.do_not_trade import apply_do_not_trade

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
                    close_price=float(close) if close not in (None, "") else None,
                )
        return apply_do_not_trade(out)

    def get_limits(self) -> Limits:
        return Limits(available_cash=None, raw={"note": "manual adapter: no live limits"})

    def get_quotes(self, symbols: list[str]) -> dict[str, float]:
        return {s: self.quotes[s] for s in symbols if s in self.quotes}

    def get_quote_detail(self, symbol: str) -> Quote | None:
        p = self.quotes.get(symbol)
        return Quote(symbol=symbol, ltp=p, bid=p, ask=p) if p else None

    def place_market_order(self, req: OrderRequest) -> OrderResult:
        return self.place_order(req)

    def place_order(self, req: OrderRequest) -> OrderResult:
        kind = "limit" if req.order_type == "L" else "market"
        return OrderResult(req, False, None,
                           f"manual adapter: {kind} order NOT sent (generate the list and place it in the broker app)")
