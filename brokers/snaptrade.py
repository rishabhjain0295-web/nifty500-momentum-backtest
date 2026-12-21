"""
SnapTrade adapter (Canada / Wealthsimple) implementing brokers.base.

SnapTrade is a supported partner API: connect a Wealthsimple brokerage
account through SnapTrade's Connection Portal, then read holdings and
place trades through SnapTrade's normalized API -- no Wealthsimple
password/OTP handling and no static-IP rule (unlike the direct Kotak and
unofficial Wealthsimple adapters).

Auth modes (both signed-request HMAC-SHA256, see SnapTrade docs
"Request Signatures": canonical JSON {content, path, query} signed with
the consumer key, base64 in the Signature header; clientId+timestamp
query params on every request):

  Personal (simplest for a single-user dashboard): the user's own
  Personal clientId + consumerKey from the SnapTrade dashboard; no
  userId/userSecret. Brokerage connections are made in the SnapTrade
  dashboard/portal first.
  Commercial: partner clientId + consumerKey, plus a registered
  SnapTrade user (userId chosen by us + generated userSecret):
  POST /snapTrade/registerUser -> userSecret (stored like Kotak creds);
  POST /snapTrade/login -> Connection Portal URL (expires 5 min) where
  the user connects Wealthsimple with their own broker login there.

Credentials persist on this host only (.streamlit/snaptrade_creds.json,
0600, gitignored).

Endpoints used (api.snaptrade.com):
  POST /snapTrade/registerUser          commercial user registration
  POST /snapTrade/login                 connection-portal URL (commercial)
  GET  /accounts/all                    connected accounts
  GET  /accounts/{id}/positions/all     holdings (V2 positions)
  GET  /accounts/{id}/balances/v2       buying power / cash
  GET  /accounts/{id}/quotes            quotes (<=10/call; also resolves
                                        universal_symbol_id, preferring
                                        CAD/TSX/NEO listings so CDR tickers
                                        resolve to the CDR, not the US stock)
  POST /trade/place                     market/limit orders
  GET  /accounts/{id}/orders/all        order book (fill polling)

Execution semantics mirror Kotak/Wealthsimple adapters: exactly one
attempt per order (transport errors ambiguous -> never retried), limit-
at-touch sequential pricing with stale-quote guard, two-phase
place_rebalance_orders (sells -> wait fills -> buys gated to realised
proceeds incl. profit/loss, unique trador- tags carried in messages;
client_order_id is a fresh UUID per order as SnapTrade requires).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
import uuid
from pathlib import Path
from urllib.parse import urlencode

from brokers.base import Holding, Limits, OrderRequest, OrderResult, Quote
from brokers.do_not_trade import apply_do_not_trade

BASE_URL = "https://api.snaptrade.com"
CREDS_CACHE = Path(__file__).resolve().parent.parent / ".streamlit" / "snaptrade_creds.json"
DASHBOARD_URL = "https://dashboard.snaptrade.com/"


class SnapTradeSessionExpiredError(RuntimeError):
    """Auth rejected (bad signature/credentials or disconnected brokerage)
    -- caller should show the connection form again."""


def load_creds_cache() -> dict:
    try:
        if CREDS_CACHE.exists():
            return json.loads(CREDS_CACHE.read_text())
    except Exception:
        pass
    return {}


def save_creds_cache(creds: dict) -> None:
    try:
        CREDS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        CREDS_CACHE.write_text(json.dumps({k: creds.get(k, "") for k in
                                           ("ST_MODE", "ST_CLIENT_ID", "ST_CONSUMER_KEY",
                                            "ST_USER_ID", "ST_USER_SECRET", "ST_ACCOUNT_ID")}))
        try:
            os.chmod(CREDS_CACHE, 0o600)
        except Exception:
            pass
    except Exception:
        pass


def clear_creds_cache() -> None:
    try:
        CREDS_CACHE.unlink(missing_ok=True)
    except Exception:
        pass


def cad_cash_balance(limits) -> float:
    """CAD cash from a Limits/raw balances payload: sum of the `cash`
    legs denominated in CAD (list-of-dicts or dict shapes). Falls back
    to Limits.available_cash (buying power) when no cash legs parse,
    else 0.0. Buying power is only a fallback -- cash legs are the
    actual spendable balance and can't be inflated by margin."""
    raw = getattr(limits, "raw", None) or {}
    cash = raw.get("cash") if isinstance(raw, dict) else None
    total: float | None = None
    if isinstance(cash, list):
        total = 0.0
        for leg in cash:
            if not isinstance(leg, dict):
                continue
            cur = leg.get("currency")
            code = cur.get("code") if isinstance(cur, dict) else cur
            if code and str(code).upper() != "CAD":
                continue
            amt = _f(leg.get("amount"))
            if amt is not None:
                total += amt
        if total == 0.0:
            total = None if not cash else 0.0
    elif isinstance(cash, dict):
        # {'CAD': {'amount': ...}} or {'amount': ..., 'currency': {...}}
        if "amount" in cash:
            amt = _f(cash.get("amount"))
            total = amt
        else:
            total = 0.0
            for cur_code, leg in cash.items():
                if str(cur_code).upper() != "CAD" or not isinstance(leg, dict):
                    continue
                amt = _f(leg.get("amount"))
                if amt is not None:
                    total += amt
    if total is not None:
        return float(total)
    avail = getattr(limits, "available_cash", None)
    return float(avail) if avail is not None else 0.0


def _norm_symbol(sym) -> str:
    """SnapTrade symbol (SHOP.TO / AP.UN) -> app ca_stocks form (SHOP / AP-UN)."""
    s = str(sym or "").strip().upper()
    for suffix in (".TO", ".V"):
        if s.endswith(suffix) and len(s) > len(suffix):
            s = s[: -len(suffix)]
            break
    return s.replace(".", "-")


def _f(v) -> float | None:
    if isinstance(v, dict):
        v = v.get("amount")
    try:
        return float(v) if v is not None and v != "" else None
    except (TypeError, ValueError):
        return None


class SnapTradeClient:
    """BrokerClient implementation for SnapTrade (Wealthsimple via portal)."""

    name = "snaptrade"

    def __init__(self, client_id=None, consumer_key=None, user_id=None,
                 user_secret=None, account_id=None, mode=None):
        """Credentials: explicit args > ST_* env vars > persisted creds file.
        mode: "personal" (default) or "commercial" (user_id/secret required)."""
        _disk = {}
        try:
            _disk = load_creds_cache()
        except Exception:
            pass
        self.mode = str(mode or os.environ.get("ST_MODE") or _disk.get("ST_MODE") or "personal").lower()
        self.client_id = client_id or os.environ.get("ST_CLIENT_ID") or _disk.get("ST_CLIENT_ID")
        self.consumer_key = consumer_key or os.environ.get("ST_CONSUMER_KEY") or _disk.get("ST_CONSUMER_KEY")
        self.user_id = user_id or os.environ.get("ST_USER_ID") or _disk.get("ST_USER_ID")
        self.user_secret = user_secret or os.environ.get("ST_USER_SECRET") or _disk.get("ST_USER_SECRET")
        self.account_id = account_id or os.environ.get("ST_ACCOUNT_ID") or _disk.get("ST_ACCOUNT_ID")
        self._accounts_cache: list[dict] | None = None
        self._security_cache: dict[str, dict] = {}
        self._sess = None

    @property
    def _commercial(self) -> bool:
        return self.mode == "commercial"

    def _http(self):
        if self._sess is None:
            import requests as _rq
            self._sess = _rq.Session()
        return self._sess

    # -- signed requests ---------------------------------------------------------
    def _signed_request(self, method: str, path: str, extra_query=None,
                        body: dict | None = None, include_user: bool | None = None):
        if not self.client_id or not self.consumer_key:
            raise RuntimeError("SnapTrade Client ID / Consumer Key required (enter them in the dialog).")
        query: list[tuple[str, str]] = [("clientId", str(self.client_id)),
                                        ("timestamp", str(int(time.time())))]
        _with_user = self._commercial if include_user is None else include_user
        if _with_user:
            if not self.user_id or not self.user_secret:
                raise RuntimeError("SnapTrade Commercial mode needs User ID + User Secret "
                                   "(register the user first).")
            query += [("userId", str(self.user_id)), ("userSecret", str(self.user_secret))]
        if extra_query:
            query += list(extra_query)
        qs = urlencode(query)
        sig_payload = {"content": body if body else None, "path": path, "query": qs}
        canonical = json.dumps(sig_payload, separators=(",", ":"), sort_keys=True)
        signature = base64.b64encode(
            hmac.new(str(self.consumer_key).encode(), canonical.encode(), hashlib.sha256).digest()
        ).decode()
        resp = self._http().request(
            method, f"{BASE_URL}{path}?{qs}", json=body,
            headers={"Signature": signature, "Content-Type": "application/json",
                     "Accept": "application/json"}, timeout=30)
        return resp

    def _api(self, method: str, path: str, extra_query=None, body=None,
             include_user: bool | None = None):
        resp = self._signed_request(method, path, extra_query=extra_query, body=body,
                                     include_user=include_user)
        if resp.status_code in (401, 403):
            raise SnapTradeSessionExpiredError(
                f"{method} {path} failed (HTTP {resp.status_code}, auth rejected): {(resp.text or '')[:300]}")
        if resp.status_code == 429:
            _wait = resp.headers.get("Retry-After") or resp.headers.get("X-RateLimit-Reset") or "?"
            raise RuntimeError(f"SnapTrade rate-limited (HTTP 429, retry after {_wait}s): {(resp.text or '')[:200]}")
        if resp.status_code >= 400:
            raise RuntimeError(f"{method} {path} failed (HTTP {resp.status_code}): {(resp.text or '')[:400]}")
        try:
            return resp.json()
        except Exception:
            return {}

    # -- connection management -----------------------------------------------------
    def register_user(self, user_id: str | None = None) -> str:
        """Commercial only: register a SnapTrade user, persist+return secret."""
        uid = str(user_id or self.user_id or "trador-canada").strip()
        data = self._api("POST", "/snapTrade/registerUser", body={"userId": uid},
                         include_user=False)
        secret = (data or {}).get("userSecret")
        if not secret:
            raise RuntimeError(f"SnapTrade registerUser returned no userSecret: {str(data)[:300]}")
        self.user_id = uid
        self.user_secret = str(secret)
        save_creds_cache({"ST_MODE": "commercial", "ST_CLIENT_ID": self.client_id or "",
                          "ST_CONSUMER_KEY": self.consumer_key or "", "ST_USER_ID": uid,
                          "ST_USER_SECRET": self.user_secret,
                          "ST_ACCOUNT_ID": self.account_id or ""})
        return self.user_secret

    def login_portal_url(self) -> str:
        """Commercial only: Connection Portal URL (expires in 5 minutes) where
        the user connects their Wealthsimple brokerage account."""
        if not self._commercial:
            return DASHBOARD_URL
        data = self._api("POST", "/snapTrade/login", body={})
        url = (data or {}).get("redirectURI") or (data or {}).get("redirectUri")
        if not url:
            raise RuntimeError(f"SnapTrade login returned no redirectURI: {str(data)[:300]}")
        return str(url)

    def connect(self) -> None:
        """Validate credentials by listing connected accounts (may be empty
        until the brokerage is linked in the portal)."""
        self._accounts_cache = None
        self.get_accounts()

    def logout(self) -> None:
        self._accounts_cache = None
        self._security_cache = {}

    # -- accounts / holdings / limits -------------------------------------------
    def get_accounts(self) -> list[dict]:
        if self._accounts_cache is None:
            data = self._api("GET", "/accounts/all")
            rows = data.get("results") if isinstance(data, dict) else data
            self._accounts_cache = [r for r in (rows or []) if isinstance(r, dict)
                                    and str(r.get("status") or "open").lower()
                                    not in ("closed", "inactive", "disabled", "terminated")] \
                if isinstance(rows, list) else []
        return list(self._accounts_cache)

    @staticmethod
    def _balance_amount(a: dict) -> float | None:
        # Lite /accounts/all objects carry net_value {amount, currency};
        # full Account objects carry balance.total {amount, currency}.
        for src in (a.get("net_value"), (a.get("balance") or {}).get("total")
                    if isinstance(a.get("balance"), dict) else None):
            v = _f(src)
            if v is not None:
                return v
        return None

    @staticmethod
    def _balance_currency(a: dict) -> str:
        for src in (a.get("net_value"), (a.get("balance") or {}).get("total")
                    if isinstance(a.get("balance"), dict) else None):
            if isinstance(src, dict):
                c = src.get("currency")
                code = c.get("code") if isinstance(c, dict) else c
                if code:
                    return str(code).strip()
        return ""

    @staticmethod
    def account_label(a: dict) -> str:
        """Friendly selector label from the fields SnapTrade actually
        returns on /accounts/all (lite objects): display_name
        ('Wealthsimple Trade TFSA'), masked_account_number ('****zn3A'),
        net_value — e.g. 'Wealthsimple Trade TFSA · ****zn3A · CAD 41,363'.
        Falls back to full-Account fields (name/institution_name/number)."""
        primary = str(a.get("display_name") or a.get("name") or "").strip()
        inst = str(a.get("institution_name") or "").strip()
        typ = str(a.get("raw_type") or a.get("account_category") or a.get("account_type") or "").strip()
        if not primary:
            primary = typ or "Account"
        parts = [primary]
        low = primary.lower()
        if inst and inst.lower() not in low:
            parts.append(inst)
            low += " " + inst.lower()
        if typ and typ.lower() not in low:
            parts.append(typ)
        masked = str(a.get("masked_account_number") or "").strip()
        num = str(a.get("number") or "").strip()
        if masked:
            parts.append(masked if masked.startswith("*") else f"••{masked[-4:]}")
        elif len(num) >= 4:
            parts.append(f"••{num[-4:]}")
        bal_amt = SnapTradeClient._balance_amount(a)
        if bal_amt:
            cur = SnapTradeClient._balance_currency(a)
            parts.append(f"{cur} {bal_amt:,.0f}" if cur else f"{bal_amt:,.0f}")
        return " · ".join(parts)

    def _persist_account_id(self, account_id) -> None:
        """Remember the last-selected account in the saved creds (merged
        with whatever is already on disk -- never session-only creds, so
        an empty session dict can't wipe the saved keys). No-op once this
        client instance has persisted the same id."""
        aid = str(account_id or "")
        if not aid or getattr(self, "_persisted_account_id", None) == aid:
            return
        self._persisted_account_id = aid
        try:
            disk = load_creds_cache()
            if str(disk.get("ST_ACCOUNT_ID") or "") != aid:
                save_creds_cache({**disk, "ST_ACCOUNT_ID": aid})
        except Exception:
            pass

    def _resolve_account_id(self) -> str | None:
        accounts = self.get_accounts()
        if not accounts:
            return str(self.account_id) if self.account_id else None
        by_id = {str(a.get("id")): a for a in accounts}
        # Prefer the explicitly saved account -- unless it is unfunded while
        # another linked account holds a balance (e.g. an auto-selected
        # CARD/cash account saved before balances were considered), in
        # which case default to the largest funded investment account.
        if self.account_id and str(self.account_id) in by_id:
            _mine = self._balance_amount(by_id[str(self.account_id)])
            _best_amt = max((self._balance_amount(a) or 0.0) for a in accounts)
            if _mine is None or _mine > 0 or not _best_amt:
                # Explicit/last-selected account: make sure it is the one
                # persisted on disk (covers selections made via selectors
                # that only set client.account_id in memory).
                self._persist_account_id(self.account_id)
                return str(self.account_id)
        def _score(a: dict):
            blob = json.dumps(a).lower()
            ws = 1 if "wealthsimple" in blob else 0
            inv = 1 if str(a.get("kind") or "").lower() == "investment" else 0
            return (ws, inv, self._balance_amount(a) or 0.0)
        chosen = max(accounts, key=_score)
        self.account_id = str(chosen.get("id"))
        # Persist the auto-choice too, so the next session resolves to the
        # same account instead of re-deciding (and possibly flipping).
        self._persist_account_id(self.account_id)
        return self.account_id

    def get_holdings(self) -> dict[str, Holding]:
        account_id = self._resolve_account_id()
        if not account_id:
            return {}
        data = self._api("GET", f"/accounts/{account_id}/positions/all")
        rows = data.get("results") if isinstance(data, dict) else data
        out: dict[str, Holding] = {}
        for row in (rows or []):
            if not isinstance(row, dict):
                continue
            inst = row.get("instrument") or {}
            kind = str(inst.get("kind") or "").lower()
            if kind and kind not in ("stock", "etf", "adr", "preferred_stock", "cef", "mutualfund", "bond", "other"):
                continue
            sym = _norm_symbol(inst.get("raw_symbol") or inst.get("symbol") or row.get("symbol"))
            units = _f(row.get("units"))
            if not sym or units is None or units <= 0:
                continue
            # SnapTrade positions report FRACTIONAL units (e.g. 5.4531) and
            # a PER-UNIT cost_basis (~price level, verified live: BDT
            # units 5.9309 @ price 84.93, cost_basis 80.83). Keep exact
            # units for valuation (whole-share truncation understated the
            # account total by every fractional remainder) while `qty`
            # stays whole shares for order diffs. Fractional-only
            # positions (<1 unit) are kept with qty=0 so display totals
            # match the broker; order diffs treat them as 0 held.
            avg = _f(row.get("cost_basis"))
            close = _f(row.get("price"))
            prev = out.get(sym)
            qty_i = int(units)
            if prev is None:
                out[sym] = Holding(sym, qty_i, avg, close_price=close,
                                   units=float(units))
            else:
                _tq = prev.qty + qty_i
                _tu = (prev.units if prev.units is not None else float(prev.qty)) + float(units)
                _avg = ((prev.avg_price * (prev.units if prev.units is not None else prev.qty)
                         + avg * units) / _tu
                        if (prev.avg_price and avg and _tu > 0) else (prev.avg_price or avg))
                out[sym] = Holding(sym, _tq, _avg,
                                   close_price=close or prev.close_price,
                                   units=_tu)
        return apply_do_not_trade(out)

    def _find_buying_power(self, obj) -> float | None:
        if isinstance(obj, dict):
            if "buying_power" in obj:
                candidates = []
                bp = obj.get("buying_power")
                if isinstance(bp, list):
                    for e in bp:
                        if isinstance(e, dict):
                            cur = e.get("currency")
                            code = cur.get("code") if isinstance(cur, dict) else cur
                            candidates.append((str(code or "").upper(), _f(e.get("amount"))))
                elif isinstance(bp, dict):
                    cur = bp.get("currency")
                    code = cur.get("code") if isinstance(cur, dict) else cur
                    candidates.append((str(code or "").upper(), _f(bp.get("amount"))))
                else:
                    candidates.append(("", _f(bp)))
                for code, amt in candidates:
                    if amt is not None and code in ("CAD", ""):
                        return amt
            for v in obj.values():
                found = self._find_buying_power(v)
                if found is not None:
                    return found
        elif isinstance(obj, list):
            for v in obj:
                found = self._find_buying_power(v)
                if found is not None:
                    return found
        return None

    def get_limits(self) -> Limits:
        account_id = self._resolve_account_id()
        if not account_id:
            return Limits(available_cash=None, raw={})
        try:
            data = self._api("GET", f"/accounts/{account_id}/balances/v2")
        except Exception:
            data = self._api("GET", f"/accounts/{account_id}/balances")
        return Limits(available_cash=self._find_buying_power(data), raw=data if isinstance(data, dict) else {})

    def get_cash_balance(self) -> float:
        """CAD cash balance from the balances payload (the `cash` legs,
        not buying power -- margin buying power must not inflate the
        sizing base). Falls back to available_cash when no cash legs
        are reported; 0.0 when nothing parses."""
        return cad_cash_balance(self.get_limits())

    # -- securities / quotes ------------------------------------------------------
    def _snap_tickers(self, symbol: str) -> list[str]:
        sym = _norm_symbol(symbol)
        dotted = sym.replace("-", ".")
        variants: list[str] = []
        for v in (f"{sym}.TO", f"{dotted}.TO", sym, dotted):
            if v not in variants:
                variants.append(v)
        return variants

    def _quotes_for_tickers(self, tickers: list[str]) -> list[dict]:
        account_id = self._resolve_account_id()
        if not account_id:
            return []
        data = self._api("GET", f"/accounts/{account_id}/quotes",
                         extra_query=[("symbols", ",".join(tickers)), ("use_ticker", "true")])
        rows = data.get("results") if isinstance(data, dict) else data
        return [r for r in (rows or []) if isinstance(r, dict)] if isinstance(rows, list) else []

    def _resolve_security(self, symbol: str) -> dict | None:
        """Resolve to a SnapTrade universal symbol, preferring CAD/TSX/NEO
        listings (so a CDR ticker resolves to the CDR, not the US stock)."""
        key = _norm_symbol(symbol)
        if key in self._security_cache:
            return self._security_cache[key]
        rows = self._quotes_for_tickers(self._snap_tickers(key))
        best = None
        best_score = -1
        for r in rows:
            uni = r.get("symbol") or {}
            raw = _norm_symbol(uni.get("raw_symbol") or uni.get("symbol"))
            if raw != key:
                continue
            cur = uni.get("currency")
            code = str(cur.get("code") if isinstance(cur, dict) else cur or "").upper()
            exch = uni.get("exchange") or {}
            mic = str(exch.get("mic_code") or exch.get("code") or "").upper()
            score = 0
            if code == "CAD":
                score += 4
            if mic in ("XTSE", "XTSX", "NEOE") or "TSX" in mic or "NEO" in mic:
                score += 4
            if str(uni.get("symbol") or "").upper().endswith(".TO"):
                score += 1
            if score > best_score:
                best_score = score
                best = {"universal_symbol_id": uni.get("id"), "ticker": uni.get("symbol"),
                        "quote_row": r}
        if best:
            self._security_cache[key] = best
        return best

    @staticmethod
    def _quote_from_row(row: dict | None, fallback_symbol: str) -> Quote | None:
        if not row:
            return None
        uni = row.get("symbol") or {}
        sym = _norm_symbol(uni.get("raw_symbol") or uni.get("symbol") or fallback_symbol)
        ltp = _f(row.get("last_trade_price"))
        bid = _f(row.get("bid_price"))
        ask = _f(row.get("ask_price"))
        if ltp is None and bid is None and ask is None:
            return None
        return Quote(symbol=sym, ltp=ltp, bid=bid, ask=ask, tick_size=0.01)

    def get_quote_detail(self, symbol: str) -> Quote | None:
        sec = self._resolve_security(symbol)
        if sec:
            q = self._quote_from_row(sec.get("quote_row"), symbol)
            if q is not None:
                return q
        return None

    def get_quotes(self, symbols: list[str]) -> dict[str, float]:
        out: dict[str, float] = {}
        for s in symbols:
            try:
                q = self.get_quote_detail(s)
            except SnapTradeSessionExpiredError:
                raise
            except Exception:
                q = None
            px = (q.ltp or q.ask or q.bid) if q is not None else None
            if px:
                out[s] = float(px)
        return out

    # -- trading (exactly one attempt; mirrors Kotak/Wealthsimple safety) ----------
    def place_order(self, req: OrderRequest) -> OrderResult:
        _units = round(float(req.qty), 4)
        _is_frac = _units > 0 and not float(_units).is_integer()
        # Wealthsimple rejects fractional LIMIT orders (400/1141), and
        # fractional BUY orders by units too ("please use a whole number
        # of units, or provide a notional value"). So: fractional orders
        # always go as MARKET; fractional BUYs carry notional_value
        # (qty x reference price, units=null) instead of units, while
        # fractional SELLs sell exact units. Whole-share orders unchanged.
        _frac_limit = (req.order_type == "L" and _is_frac)
        _frac_buy_notional = _is_frac and str(req.side).upper() == "BUY"
        if _frac_buy_notional and (not req.price or req.price <= 0):
            return OrderResult(req, False, None,
                               "fractional BUY requires a reference price to compute its "
                               "notional value (fetch a fresh quote first) -- order NOT sent")
        if req.order_type == "L" and not _frac_limit and (not req.price or req.price <= 0):
            return OrderResult(req, False, None,
                               "limit order requires a positive price (fetch a fresh quote first)")
        account_id = None
        try:
            account_id = self._resolve_account_id()
            sec = self._resolve_security(req.symbol)
        except SnapTradeSessionExpiredError as e:
            return OrderResult(req, False, None, f"{e} [reauth-required]")
        except Exception as e:
            return OrderResult(req, False, None, f"security resolution failed for {req.symbol}: {e}")
        if not account_id:
            return OrderResult(req, False, None,
                               "no SnapTrade account connected -- link Wealthsimple in the Connection Portal first")
        if _units <= 0:
            return OrderResult(req, False, None,
                               f"qty must be positive (got {req.qty!r}) -- order NOT sent")
        _notional = round(_units * float(req.price), 2) if _frac_buy_notional else None
        body: dict = {
            "account_id": str(account_id),
            "action": "BUY" if req.side == "BUY" else "SELL",
            "order_type": "Market" if (_frac_limit or _frac_buy_notional) else ("Limit" if req.order_type == "L" else "Market"),
            "time_in_force": "Day",
            # Fractional BUYs go by notional_value with units=null (API
            # mutual exclusivity); everything else sends units (whole
            # numbers as ints, fractional sells at 4dp broker precision).
            "units": None if _frac_buy_notional else (int(_units) if float(_units).is_integer() else _units),
            "notional_value": _notional,
            "client_order_id": str(uuid.uuid4()),
        }
        if sec and sec.get("universal_symbol_id"):
            body["universal_symbol_id"] = sec["universal_symbol_id"]
            body["symbol"] = None
        else:
            body["symbol"] = (sec or {}).get("ticker") or f"{_norm_symbol(req.symbol)}.TO"
            body["universal_symbol_id"] = None
        if req.order_type == "L" and not _frac_limit:
            body["price"] = round(float(req.price), 2)
        try:
            resp = self._signed_request("POST", "/trade/place", body=body)
        except SnapTradeSessionExpiredError as e:
            return OrderResult(req, False, None, f"{e} [reauth-required]")
        except Exception as e:  # ambiguous: may have executed -- reconcile, don't retry
            return OrderResult(req, False, None, f"transport error (reconcile via order book): {e}")
        if resp.status_code in (401, 403):
            return OrderResult(req, False, None,
                               f"POST /trade/place failed (HTTP {resp.status_code}, auth rejected): {(resp.text or '')[:300]} [reauth-required]")
        if resp.status_code == 429:
            return OrderResult(req, False, None,
                               f"POST /trade/place rate-limited (HTTP 429): {(resp.text or '')[:200]}")
        try:
            data = resp.json()
        except Exception:
            data = {}
        if resp.status_code >= 400:
            return OrderResult(req, False, None,
                               f"POST /trade/place failed (HTTP {resp.status_code}): {(resp.text or str(data))[:400]}")
        oid = data.get("brokerage_order_id") or data.get("brokerage_group_order_id")
        status = str(data.get("status") or "").upper()
        ok = bool(oid) and status not in ("REJECTED", "FAILED")
        msg = f"status={status}" if status else ""
        if _frac_buy_notional:
            msg = (f"{msg} fractional BUY by notional ${_notional:,.2f} "
                   f"(market; fills ~{_units:,.4f} units at execution price)").strip()
        elif _frac_limit:
            msg = (f"{msg} fractional qty -> market order "
                   f"(fractional limit orders not supported)").strip()
        if req.tag:
            msg = (f"{msg} tag={req.tag}").strip()
        return OrderResult(req, ok, str(oid) if oid else None, msg, data if isinstance(data, dict) else {})

    def place_market_order(self, req: OrderRequest) -> OrderResult:
        return self.place_order(req)

    # -- limit-at-touch + two-phase rebalance (mirrors Kotak/Wealthsimple) -------
    def _place_limit_at_touch_batch(self, requests, reference_prices=None,
                                    max_stale_pct: float = 0.5, tag: str = "trador",
                                    cost_budget_state: dict | None = None) -> list[OrderResult]:
        import math
        tick = 0.01
        results: list[OrderResult] = []
        stopped = False
        for req in requests:
            if stopped:
                results.append(OrderResult(
                    req, False, None,
                    "skipped: batch stopped (stale/missing quote or session expiry on an earlier order)"))
                continue
            quote = None
            _quote_err = ""
            try:
                quote = self.get_quote_detail(req.symbol)
            except SnapTradeSessionExpiredError as e:
                results.append(OrderResult(req, False, None, f"{e} [reauth-required]"))
                stopped = True
                continue
            except Exception as e:
                quote = None
                _quote_err = str(e)
            touch = quote.ask if req.side == "BUY" else quote.bid if quote else None
            if quote is None or not touch:
                results.append(OrderResult(
                    req, False, None,
                    f"no fresh quote for {req.symbol} ({_quote_err or 'empty book'}) — batch stopped, order NOT sent"))
                stopped = True
                continue
            ref = (reference_prices or {}).get(req.symbol)
            if ref and ref > 0 and abs(touch / ref - 1.0) * 100.0 > max_stale_pct:
                results.append(OrderResult(
                    req, False, None,
                    f"stale-touch guard: {req.side} {req.symbol} touch {touch:.2f} vs reference "
                    f"{ref:.2f} ({abs(touch/ref-1)*100:.2f}% > {max_stale_pct}%) — batch stopped, order NOT sent"))
                stopped = True
                continue
            price = (math.ceil(touch / tick - 1e-9) * tick if req.side == "BUY"
                     else math.floor(touch / tick + 1e-9) * tick)
            price = round(price, 2)
            _buy_cost = price * float(req.qty) if req.side == "BUY" else 0.0
            if cost_budget_state is not None and req.side == "BUY":
                _remaining = float(cost_budget_state.get("remaining", 0.0))
                if _buy_cost > _remaining + 1e-9:
                    results.append(OrderResult(
                        req, False, None,
                        f"skipped: buy cost ${ _buy_cost:,.2f} exceeds remaining trador "
                        f"sale proceeds ${_remaining:,.2f} (realised incl. any loss on "
                        f"holdings sold) -- NOT sent"))
                    continue
            _base_tag = (req.tag or tag or "trador").strip()
            _uniq = _base_tag if (len(_base_tag) > 7 and _base_tag.rsplit("-", 1)[-1].isdigit()) \
                else f"{_base_tag}-{time.time_ns()}"
            _is_frac = not float(req.qty).is_integer()
            if _is_frac:
                # Wealthsimple rejects fractional LIMIT orders (400/1141)
                # and fractional BUYs by units; fractional quantities go
                # as MARKET orders at the touch (price above still used
                # for the stale guard + budget, and as the notional
                # reference for fractional BUYs). Fractional SELLs sell
                # exact units; fractional BUYs send notional_value.
                res = self.place_order(OrderRequest(
                    symbol=req.symbol, side=req.side, qty=req.qty, exch=req.exch,
                    product=req.product, order_type="MKT", price=price,
                    validity=req.validity, tag=_uniq))
                _how = ("by notional value" if str(req.side).upper() == "BUY"
                        else "exact units")
                res.message = (f"{res.message} | fractional qty -> market order { _how} @ touch "
                               f"{price:.2f} (bid {quote.bid}, ask {quote.ask}, "
                               f"ltp {quote.ltp})").strip(" |")
            else:
                res = self.place_order(OrderRequest(
                    symbol=req.symbol, side=req.side, qty=req.qty, exch=req.exch,
                    product=req.product, order_type="L", price=price,
                    validity=req.validity, tag=_uniq))
                res.message = (f"{res.message} | limit {price:.2f} @ touch "
                               f"(bid {quote.bid}, ask {quote.ask}, ltp {quote.ltp})").strip(" |")
            if cost_budget_state is not None and req.side == "BUY" and res.ok:
                cost_budget_state["remaining"] = max(
                    0.0, float(cost_budget_state.get("remaining", 0.0)) - _buy_cost)
                cost_budget_state["spent"] = float(cost_budget_state.get("spent", 0.0)) + _buy_cost
                res.message += (f" | sale-proceeds budget left "
                                f"${cost_budget_state['remaining']:,.2f}")
            results.append(res)
            if "[reauth-required]" in res.message:
                stopped = True
        return results

    def place_limit_orders_at_touch(self, requests, reference_prices=None,
                                    max_stale_pct: float = 0.5, tag: str = "trador") -> list[OrderResult]:
        return self._place_limit_at_touch_batch(requests, reference_prices,
                                                max_stale_pct=max_stale_pct, tag=tag)

    def _order_book_rows(self) -> list[dict]:
        account_id = self._resolve_account_id()
        if not account_id:
            return []
        data = self._api("GET", f"/accounts/{account_id}/orders/all",
                         extra_query=[("state", "all"), ("days", "30")])
        rows = data.get("results") if isinstance(data, dict) else data
        out: list[dict] = []
        for r in (rows or []):
            if not isinstance(r, dict):
                continue
            legs = r.get("legs") if isinstance(r.get("legs"), list) else None
            if legs:
                for leg in legs:
                    if isinstance(leg, dict):
                        out.append({
                            "brokerage_order_id": r.get("brokerage_order_id") or leg.get("leg_id"),
                            "status": leg.get("status") or r.get("status"),
                            "total_quantity": leg.get("total_quantity") or r.get("total_quantity"),
                            "filled_quantity": leg.get("filled_quantity") or 0,
                            "execution_price": leg.get("execution_price"),
                        })
            else:
                out.append(r)
        return out

    def _wait_for_sell_fills(self, sell_results, timeout_s: float = 60.0,
                             poll_s: float = 2.0) -> dict[str, dict]:
        wanted: dict[str, float] = {}
        for res in sell_results:
            if res.ok and res.order_id:
                wanted[str(res.order_id)] = float(res.request.qty)
        status: dict[str, dict] = {
            oid: {"qty": q, "filled_qty": 0, "avg_price": None, "status": "pending", "settled": False}
            for oid, q in wanted.items()}
        if not wanted:
            return status
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            try:
                rows = self._order_book_rows()
            except SnapTradeSessionExpiredError as e:
                for st in status.values():
                    st.update(status="session-expired", error=str(e)[:200])
                break
            except Exception:
                rows = []
            by_id = {str(r.get("brokerage_order_id") or r.get("order_id") or r.get("id")): r
                     for r in rows if (r.get("brokerage_order_id") or r.get("order_id") or r.get("id"))}
            all_settled = True
            for oid, qty in wanted.items():
                row = by_id.get(oid)
                if not row:
                    all_settled = False
                    continue
                filled = float(_f(row.get("filled_quantity")) or 0)
                avg = _f(row.get("execution_price"))
                ordst = str(row.get("status") or "").lower()
                settled = filled >= qty - 1e-9 or any(
                    w in ordst for w in ("reject", "cancel", "expir", "execut", "complete", "closed", "filled"))
                status[oid].update(filled_qty=filled, avg_price=avg,
                                   status=ordst or "unknown", settled=settled)
                if not settled:
                    all_settled = False
            if all_settled or time.monotonic() >= deadline:
                break
            time.sleep(max(0.01, min(float(poll_s or 0.01),
                                     max(0.0, deadline - time.monotonic()))))
        return status

    def place_rebalance_orders(self, requests, *, use_limit_touch: bool = True,
                               reference_prices: dict | None = None,
                               max_stale_pct: float = 0.5, tag: str = "trador",
                               sell_fill_timeout_s: float = 60.0,
                               poll_interval_s: float = 2.0,
                               starting_cash: float = 0.0) -> list[OrderResult]:
        """Two-phase rebalance (mirrors Kotak/Wealthsimple): sells first,
        wait for fills, then buys gated to realised proceeds plus any
        starting cash the caller includes in the sizing base."""
        sells = [r for r in requests if r.side == "SELL"]
        buys = [r for r in requests if r.side != "SELL"]

        def _place_batch(batch, budget_state=None):
            if use_limit_touch:
                return self._place_limit_at_touch_batch(
                    batch, reference_prices, max_stale_pct=max_stale_pct, tag=tag,
                    cost_budget_state=budget_state)
            out: list[OrderResult] = []
            stopped = False
            for req in batch:
                if stopped:
                    out.append(OrderResult(req, False, None,
                                           "skipped: batch stopped (session expiry on an earlier order)"))
                    continue
                _est_cost = None
                if budget_state is not None and req.side == "BUY":
                    _est = None
                    try:
                        _q = self.get_quote_detail(req.symbol)
                        _est = _q.ask if _q else None
                    except SnapTradeSessionExpiredError as e:
                        out.append(OrderResult(req, False, None, f"{e} [reauth-required]"))
                        stopped = True
                        continue
                    except Exception:
                        _est = None
                    if not _est:
                        _est = (reference_prices or {}).get(req.symbol)
                    if _est:
                        _est_cost = float(_est) * float(req.qty)
                        _remaining = float(budget_state.get("remaining", 0.0))
                        if _est_cost > _remaining + 1e-9:
                            out.append(OrderResult(
                                req, False, None,
                                f"skipped: est. buy cost ${_est_cost:,.2f} exceeds remaining "
                                f"trador sale proceeds ${_remaining:,.2f} -- NOT sent"))
                            continue
                if (str(req.side).upper() == "BUY" and not float(req.qty).is_integer()
                        and not req.price):
                    # Fractional BUY needs a reference price for its
                    # notional value (place_order computes it from req.price).
                    req.price = (reference_prices or {}).get(req.symbol)
                res = self.place_market_order(req)
                if budget_state is not None and req.side == "BUY" and res.ok and _est_cost:
                    budget_state["remaining"] = max(0.0, float(budget_state.get("remaining", 0.0)) - _est_cost)
                    budget_state["spent"] = float(budget_state.get("spent", 0.0)) + _est_cost
                    res.message = (f"{res.message} | sale-proceeds budget left "
                                   f"${budget_state['remaining']:,.2f} (est.)").strip(" |")
                out.append(res)
                if "[reauth-required]" in (res.message or ""):
                    stopped = True
            return out

        sell_results = _place_batch(sells)
        fill_status = self._wait_for_sell_fills(sell_results, timeout_s=sell_fill_timeout_s,
                                                poll_s=poll_interval_s)
        for res in sell_results:
            st = fill_status.get(str(res.order_id)) if res.order_id else None
            if st:
                _avg = f" @ avg {st['avg_price']:.2f}" if st.get("avg_price") else ""
                res.message = (f"{res.message} | fill {st['filled_qty']}/{st['qty']}"
                               f"{_avg} ({st['status']})").strip(" |")
        fully_filled = all(
            res.ok and res.order_id
            and fill_status.get(str(res.order_id), {}).get("filled_qty", 0) >= float(res.request.qty) - 1e-9
            for res in sell_results)
        results: list[OrderResult] = list(sell_results)
        if sells and not fully_filled:
            _filled_n = sum(1 for res in sell_results
                            if fill_status.get(str(res.order_id or ""), {}).get("filled_qty", 0)
                            >= float(res.request.qty) - 1e-9)
            for req in buys:
                results.append(OrderResult(
                    req, False, None,
                    f"skipped: buys NOT sent -- sells not fully filled "
                    f"({_filled_n}/{len(sells)} sells filled); realised sell proceeds "
                    f"(incl. profit/loss on trador holdings sold) must credit first. "
                    f"Reconcile the order book, then re-run the preview."))
            return results
        _budget_state: dict | None = None
        _proceeds = 0.0
        if sells:
            for res in sell_results:
                _st = fill_status.get(str(res.order_id or ""), {})
                _avg = (_st.get("avg_price") or res.request.price
                        or (reference_prices or {}).get(res.request.symbol))
                if _avg and _st.get("filled_qty"):
                    _proceeds += float(_st["filled_qty"]) * float(_avg)
        _starting_cash = max(0.0, float(starting_cash or 0.0))
        _available = _proceeds + _starting_cash
        if _available > 0:
            _budget_state = {"remaining": float(_available), "spent": 0.0,
                             "proceeds": float(_available)}
            if sells and _proceeds > 0:
                _fund_msg = (f"realised sale proceeds ${_proceeds:,.2f}"
                             + (f" + starting cash ${_starting_cash:,.2f}"
                                if _starting_cash > 0 else "")
                             + " fund the buys")
                for res in sell_results:
                    res.message = (f"{res.message} | {_fund_msg}").strip(" |")
        results.extend(_place_batch(buys, budget_state=_budget_state))
        return results
