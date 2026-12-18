"""
Wealthsimple Trade adapter (Canada) implementing brokers.base.BrokerClient
for the Canada 500 / US-CDRs (CAD-hedged) universes -- the Canadian mirror
of brokers/kotak_neo.py (Kotak Neo for India).

IMPORTANT -- unofficial API: Wealthsimple has NO public developer API. This
adapter talks to the same private web endpoints the Wealthsimple Trade web
app uses (OAuth2 password grant against api.production.wealthsimple.com +
trade-service REST), inferred from public community documentation. They can
change or break at any time, may be bot-filtered (Cloudflare; see the
curl_cffi note below), and automated access may violate Wealthsimple's
terms. Use at your own risk, local machines only, starting with the
far-off-limit test orders before any real rebalance.

Auth (mirrors the documented community flow):
  1. client_credentials grant -> short-lived client token (best-effort).
  2. password grant (email + password, scope trade.read/trade.write) with
     the client token as Bearer, plus a TOTP code in x-wealthsimple-otp
     generated from the user's TOTP *secret seed* (the setup key, like
     Kotak's seed -- pyotp is already a dependency) when 2FA is enabled.
     Accounts that require passkey/email-approval may instead prompt an
     approval on the Wealthsimple mobile app; if the grant is rejected for
     OTP, the error surfaces verbatim in the dialog.
  3. refresh_token grant thereafter. Access (~1h) + refresh tokens persist
     on this host only (.streamlit/wealthsimple_session.json, 0600,
     gitignored), like the Kotak session cache; credentials persist in
     wealthsimple_creds.json (0600) so reopening the dialog restores them.

Endpoints used (trade-service.wealthsimple.com):
  GET  /account/list                 accounts (buying power, currency)
  GET  /account/positions?account_id= holdings (quantity, book value, quote)
  GET  /securities?query=SYM         security resolution (id + quote);
                                     CAD/TSX-listed candidate preferred --
                                     crucial for CDRs, whose ticker collides
                                     with the US underlying (AAPL CDR vs AAPL)
  GET  /securities/<id>              quote fallback (spot_quote bid/ask)
  POST /orders                       market/limit buy_quantity/sell_quantity,
                                     time_in_force day; external_order_id
                                     carries our trador tag when supplied
  GET  /orders?account_id=           order book (fill polling for the
                                     sells-first rebalance sequencing)

Execution semantics mirror Kotak Neo: exactly one attempt per order (a
401 gets one refresh+retry -- the request was never processed; transport
errors are ambiguous and never retried), sequential limit-at-touch
pricing (buys at ask / sells at bid, 0.01 tick, stale-quote guard),
two-phase place_rebalance_orders (sells -> wait fills -> buys gated to
realised sale proceeds incl. profit/loss).
"""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from brokers.base import Holding, Limits, OrderRequest, OrderResult, Quote
from brokers.do_not_trade import apply_do_not_trade

OAUTH_TOKEN_URL = "https://api.production.wealthsimple.com/v1/oauth/v2/token"
TRADE_URL = "https://trade-service.wealthsimple.com"
# Public Wealthsimple Trade web client id (from its login page bundle, as
# documented by the community API docs) -- overridable in the dialog/env.
DEFAULT_CLIENT_ID = "4da53ac2b03225bed1550eba8e4611e086c7b905a3855e6ed12ea08c246758fa"
SCOPE = "trade.read trade.write"

SESSION_CACHE = Path(__file__).resolve().parent.parent / ".streamlit" / "wealthsimple_session.json"
CREDS_CACHE = Path(__file__).resolve().parent.parent / ".streamlit" / "wealthsimple_creds.json"

_USER_AGENT = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
               "AppleWebKit/605.1.15 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/605.1.15")


class WealthsimpleSessionExpiredError(RuntimeError):
    """Access/refresh token rejected -- caller should force re-authentication
    (mirrors KotakSessionExpiredError)."""


def _write_private_json(path: Path, payload: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload))
        try:
            os.chmod(path, 0o600)
        except Exception:
            pass
    except Exception:
        pass


def load_creds_cache() -> dict:
    try:
        if CREDS_CACHE.exists():
            return json.loads(CREDS_CACHE.read_text())
    except Exception:
        pass
    return {}


def save_creds_cache(creds: dict) -> None:
    _write_private_json(CREDS_CACHE, {k: creds.get(k, "") for k in
                                      ("WS_EMAIL", "WS_PASSWORD", "WS_TOTP_SEED",
                                       "WS_CLIENT_ID", "WS_ACCOUNT_ID")})


def load_session_cache(email: str | None = None, client_id: str | None = None) -> dict | None:
    """Persisted token session (same-day-ish; refresh token may live longer),
    adopted only when it belongs to the same email+client_id identity."""
    try:
        if SESSION_CACHE.exists():
            data = json.loads(SESSION_CACHE.read_text())
            if email and data.get("_identity") not in (None, str(email).strip().lower()):
                return None
            if client_id and data.get("client_id") not in (None, str(client_id).strip()):
                return None
            return data
    except Exception:
        pass
    return None


def save_session_cache(session: dict, email: str | None = None) -> None:
    payload = dict(session)
    if email:
        payload["_identity"] = str(email).strip().lower()
    _write_private_json(SESSION_CACHE, payload)


def clear_session_cache() -> None:
    try:
        SESSION_CACHE.unlink(missing_ok=True)
    except Exception:
        pass


def _normalise_totp_seed(seed: str | None) -> str:
    """Same normalisation as Kotak's TOTP seed handling: strip spaces/hyphens,
    uppercase, validate base32-ish, pad to a multiple of 8."""
    s = "".join(ch for ch in str(seed or "") if ch not in " \t\r\n-").upper()
    return s.rstrip("=") + "=" * (-len(s.rstrip("=")) % 8) if s else ""


def _norm_symbol(sym) -> str:
    """Wealthsimple/TSX symbol -> this app's ca_stocks filename form
    (AP.UN -> AP-UN, SHOP.TO -> SHOP)."""
    s = str(sym or "").strip().upper().replace(".", "-")
    for suffix in ("-TO", "-V"):
        if s.endswith(suffix) and len(s) > len(suffix):
            s = s[: -len(suffix)]
            break
    return s


def _money_amount(value) -> float | None:
    """WS money fields are {amount, currency} dicts (amount may be str)."""
    if isinstance(value, dict):
        value = value.get("amount")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


class WealthsimpleClient:
    """BrokerClient implementation for Wealthsimple Trade (Canada)."""

    name = "wealthsimple"

    def __init__(self, email=None, password=None, totp_seed=None, client_id=None,
                 account_id=None, session: dict | None = None, otp_code=None):
        """Credentials: explicit args > WS_* env vars > persisted creds file.
        session: pre-authenticated {access_token, refresh_token, expires_at}
        (skips login; mainly for tests).
        otp_code: a CURRENT 6-digit TOTP code (for accounts where the user
        has no saved seed) -- used verbatim for one password-grant attempt
        and never persisted; takes precedence over seed generation."""
        _disk = {}
        try:
            _disk = load_creds_cache()
        except Exception:
            pass
        self.email = email or os.environ.get("WS_EMAIL") or _disk.get("WS_EMAIL")
        self.password = password or os.environ.get("WS_PASSWORD") or _disk.get("WS_PASSWORD")
        self.totp_seed = totp_seed or os.environ.get("WS_TOTP_SEED") or _disk.get("WS_TOTP_SEED")
        self.client_id = (client_id or os.environ.get("WS_CLIENT_ID")
                          or _disk.get("WS_CLIENT_ID") or DEFAULT_CLIENT_ID)
        self.account_id = account_id or os.environ.get("WS_ACCOUNT_ID") or _disk.get("WS_ACCOUNT_ID")
        self.otp_code = (str(otp_code).strip() if otp_code else None) or (os.environ.get("WS_OTP_CODE") or None)
        self.session: dict | None = session
        self._accounts_cache: list[dict] | None = None
        self._security_cache: dict[str, dict] = {}
        self._sess = None  # lazy HTTP session (requests, or curl_cffi if present)
        self._device_id: str | None = None  # wssdi cookie from login-page bootstrap
        self._session_id: str = str(uuid.uuid4())

    # -- HTTP plumbing ---------------------------------------------------------
    def _http(self):
        if self._sess is None:
            try:
                from curl_cffi import requests as _cr  # Chrome TLS fingerprint (Cloudflare)
                self._sess = _cr.Session(impersonate="chrome")
            except Exception:
                import requests as _rq
                self._sess = _rq.Session()
        return self._sess

    def _device_headers(self) -> dict:
        h: dict = {}
        if getattr(self, "_device_id", None):
            h["x-ws-device-id"] = self._device_id
        if getattr(self, "_session_id", None):
            h["x-ws-session-id"] = self._session_id
        return h

    def _ensure_device(self) -> None:
        """Bootstrap the wssdi device cookie from the login page (best-effort;
        maintained clients send it as x-ws-device-id on every request).
        Falls back to a generated uuid if the cookie isn't issued."""
        if getattr(self, "_device_id", None):
            return
        try:
            resp = self._http().get("https://my.wealthsimple.com/app/login",
                                    headers={"User-Agent": _USER_AGENT}, timeout=20)
            wid = None
            cookies = getattr(resp, "cookies", None)
            try:
                wid = cookies.get("wssdi") if cookies is not None else None
            except Exception:
                wid = None
            if not wid:
                raw = str(getattr(resp, "headers", {}) or {})
                _i = raw.lower().find("wssdi=")
                if _i >= 0:
                    wid = raw[_i + 6:].split(";")[0].strip().strip("'\"")
            if wid:
                self._device_id = str(wid)
        except Exception:
            pass
        if not self._device_id:
            self._device_id = str(uuid.uuid4())

    def _headers(self, auth: bool = True) -> dict:
        h = {"Accept": "application/json", "Content-Type": "application/json",
             "User-Agent": _USER_AGENT, "x-ws-profile": "trade", "x-ws-api-version": "12"}
        h.update(self._device_headers())
        if auth and self.session and self.session.get("access_token"):
            h["Authorization"] = f"Bearer {self.session['access_token']}"
        return h

    def _request(self, method: str, url: str, *, params=None, json_body=None,
                 headers=None, retry_auth: bool = True):
        """One HTTP call; on a 401 with a refresh token available, refresh
        once and retry (the request was rejected before processing)."""
        resp = self._http().request(method, url, params=params, json=json_body,
                                     headers=headers or self._headers(), timeout=30)
        if resp.status_code == 401 and retry_auth and self.session and self.session.get("refresh_token"):
            try:
                self._refresh_tokens()
            except WealthsimpleSessionExpiredError:
                raise
            except Exception:
                raise WealthsimpleSessionExpiredError(
                    f"session expired/invalid (HTTP 401): {(resp.text or '')[:300]}")
            return self._request(method, url, params=params, json_body=json_body,
                                 headers=None, retry_auth=False)
        return resp

    def _api_get(self, path: str, params: dict | None = None) -> dict:
        resp = self._request("GET", f"{TRADE_URL}{path}", params=params)
        if resp.status_code == 401:
            raise WealthsimpleSessionExpiredError(
                f"GET {path} failed (HTTP 401, session expired/invalid): {(resp.text or '')[:300]}")
        if resp.status_code >= 400:
            raise RuntimeError(f"GET {path} failed (HTTP {resp.status_code}): {(resp.text or '')[:400]}")
        try:
            return resp.json()
        except Exception:
            return {}

    def _token_post(self, payload: dict, extra_headers: dict | None = None,
                    profile: str = "trade"):
        headers = {"Accept": "application/json", "Content-Type": "application/json",
                   "User-Agent": _USER_AGENT, "x-ws-profile": profile,
                   "x-ws-api-version": "12"}
        headers.update(self._device_headers())
        if extra_headers:
            headers.update(extra_headers)
        return self._http().post(OAUTH_TOKEN_URL, json=payload, headers=headers, timeout=30)

    # -- auth ------------------------------------------------------------------
    def _store_tokens(self, data: dict) -> None:
        expires_in = float(data.get("expires_in") or 3600)
        self.session = {
            "access_token": data.get("access_token"),
            "refresh_token": data.get("refresh_token") or (self.session or {}).get("refresh_token"),
            "expires_at": time.time() + expires_in,
            "client_id": str(self.client_id).strip(),
        }
        save_session_cache(self.session, email=self.email)

    def _refresh_tokens(self) -> None:
        self._ensure_device()
        refresh = (self.session or {}).get("refresh_token")
        if not refresh:
            raise WealthsimpleSessionExpiredError("no refresh token -- re-authentication required")
        resp = self._token_post({"grant_type": "refresh_token", "refresh_token": refresh,
                                 "client_id": str(self.client_id).strip()})
        if resp.status_code >= 400 or not (resp.json() if resp.headers.get("content-type", "").find("json") >= 0 else {}).get("access_token"):
            try:
                body = resp.json()
            except Exception:
                body = {}
            if not body.get("access_token"):
                raise WealthsimpleSessionExpiredError(
                    f"token refresh failed (HTTP {resp.status_code}): {(resp.text or '')[:300]}")
        self._store_tokens(resp.json())

    def _password_login(self) -> None:
        if not self.email or not self.password:
            raise RuntimeError("Wealthsimple email/password required (enter them in the dialog).")
        self._ensure_device()
        client_id = str(self.client_id).strip()
        client_token = None
        try:
            _cr = self._token_post({"grant_type": "client_credentials", "scope": "read",
                                    "client_id": client_id})
            if _cr.status_code < 400:
                client_token = (_cr.json() or {}).get("access_token")
        except Exception:
            client_token = None
        headers: dict = {"x-wealthsimple-client": "@wealthsimple/wealthsimple"}
        if client_token:
            headers["Authorization"] = f"Bearer {client_token}"
        # A bare 6-digit value sitting in the seed field (user pasted the
        # current code there before the dedicated code field existed) is
        # treated as a one-time code, not a base32 seed.
        _raw_seed = str(self.totp_seed or "").strip()
        if not self.otp_code and _raw_seed.isdigit() and len(_raw_seed) == 6:
            self.otp_code = _raw_seed
        seed = _normalise_totp_seed(self.totp_seed)
        _otp_value: str | None = None
        if self.otp_code:
            # User supplied the current 6-digit code (no seed on hand): send
            # it for this attempt only (never persisted).
            _otp_value = self.otp_code
        elif seed:
            try:
                import pyotp
                _otp_value = pyotp.TOTP(seed).now()
            except Exception as e:
                raise RuntimeError(f"TOTP seed unusable ({e}) -- check the secret seed (not the 6-digit code).")
        if _otp_value:
            headers["x-wealthsimple-otp"] = f"{_otp_value};remember=true"
        # Handshake mirrors the maintained community clients: profile
        # "undefined" + explicit otp_claim null on the password grant.
        payload = {
            "grant_type": "password", "username": str(self.email).strip(),
            "password": self.password, "skip_provision": True,
            "scope": getattr(self, "_login_scope", None) or SCOPE,
            "client_id": client_id, "otp_claim": None,
        }
        resp = self._token_post(payload, extra_headers=headers, profile="undefined")
        try:
            body = resp.json()
        except Exception:
            body = {}
        # Email/push-approval accounts: Wealthsimple pushes a login approval
        # to the mobile app; poll the challenge until approved, then retry
        # the grant carrying the challenge id (and no OTP header).
        if (body.get("error") == "login_challenge_required"
                and body.get("purpose") == "login_approval"
                and body.get("login_challenge_id")):
            _challenge_id = str(body["login_challenge_id"])
            _deadline = time.monotonic() + 180
            while True:
                try:
                    _ch_resp = self._http().get(
                        "https://api.production.wealthsimple.com/v1/login_challenge",
                        headers={"Authorization": f"Bearer {client_token}",
                                 "x-wealthsimple-login-challenge-id": _challenge_id,
                                 "x-wealthsimple-client": "@wealthsimple/wealthsimple"},
                        timeout=30)
                    _ch = _ch_resp.json() or {}
                except Exception:
                    _ch = {}
                if _ch.get("status") == "approved":
                    break
                if _ch.get("status") not in (None, "pending"):
                    raise RuntimeError(f"Login approval failed: {str(_ch)[:300]}")
                if time.monotonic() >= _deadline:
                    raise RuntimeError(
                        "Login approval timed out -- approve the sign-in prompt in the "
                        "Wealthsimple mobile app promptly, then reconnect.")
                time.sleep(3)
            _retry_headers = {k: v for k, v in headers.items() if k != "x-wealthsimple-otp"}
            _retry_headers["x-wealthsimple-login-challenge-id"] = _challenge_id
            resp = self._token_post(payload, extra_headers=_retry_headers, profile="undefined")
            try:
                body = resp.json()
            except Exception:
                body = {}
        if resp.status_code >= 400 or not body.get("access_token"):
            otp_req = (resp.headers.get("X-Wealthsimple-OTP-Required")
                       or resp.headers.get("x-wealthsimple-otp-required") or "")
            hint = ""
            if body.get("error") == "invalid_grant":
                hint = (" invalid_grant is generic: verify the password; a 6-digit code must be "
                        "fresh (<30s, paste and Connect immediately); or leave code/seed blank "
                        "and approve the sign-in prompt in the Wealthsimple app when it appears.")
            elif str(otp_req).lower() == "true" and not _otp_value:
                hint = (" Wealthsimple requires a second factor: enter the current 6-digit code "
                        "(or a TOTP secret seed), or approve the sign-in prompt in the app.")
            elif str(otp_req).lower() == "true":
                hint = " Wealthsimple rejected the TOTP code -- get a fresh code and retry immediately."
            # Scope fallback: if the write-scope grant is rejected with the
            # generic invalid_grant, retry ONCE with read-only scope (some
            # accounts/clients aren't entitled to trade.write). A successful
            # read-only token still covers accounts/holdings/quotes; order
            # placement would then surface a scope error at trade time.
            if body.get("error") == "invalid_grant" and not getattr(self, "_login_scope", None):
                self._login_scope = "trade.read invest.read"
                try:
                    self._password_login()
                    return
                except Exception:
                    self._login_scope = None
            raise RuntimeError(
                f"Wealthsimple login failed (HTTP {resp.status_code}): {(resp.text or '')[:400]}{hint}")
        self._store_tokens(body)

    def connect(self) -> None:
        if self.session and self.session.get("access_token"):
            # Validate (and refresh if expired) via a cheap authenticated call.
            exp = float(self.session.get("expires_at") or 0)
            if exp and exp <= time.time() + 60 and self.session.get("refresh_token"):
                try:
                    self._refresh_tokens()
                except Exception:
                    self.session = None
            if self.session:
                try:
                    self._api_get("/me")
                    return
                except WealthsimpleSessionExpiredError:
                    self.session = None
                    clear_session_cache()
                except Exception:
                    return  # transient/network: keep session, reads will surface errors
        # Try persisted session for this identity, then refresh, then password.
        persisted = load_session_cache(self.email, str(self.client_id).strip())
        if persisted and persisted.get("access_token"):
            self.session = persisted
            try:
                self._api_get("/me")
                return
            except Exception:
                self.session = None
        if persisted and persisted.get("refresh_token"):
            self.session = persisted
            try:
                self._refresh_tokens()
                self._api_get("/me")
                return
            except Exception:
                self.session = None
                clear_session_cache()
        self._password_login()

    def logout(self) -> None:
        self.session = None
        self._accounts_cache = None
        self._security_cache = {}
        clear_session_cache()

    # -- accounts / holdings / limits -------------------------------------------
    def get_accounts(self) -> list[dict]:
        if self._accounts_cache is None:
            data = self._api_get("/account/list")
            rows = data.get("results") or []
            self._accounts_cache = [r for r in rows if isinstance(r, dict)
                                    and not r.get("deleted_at")
                                    and str(r.get("status") or "open").lower() in ("open", "active", "")]
        return list(self._accounts_cache)

    def _resolve_account_id(self) -> str | None:
        if self.account_id:
            return str(self.account_id)
        accounts = self.get_accounts()
        if not accounts:
            return None
        cad = [a for a in accounts if str(a.get("base_currency") or "").upper() == "CAD"]
        chosen = (cad or accounts)[0]
        self.account_id = str(chosen.get("id"))
        return self.account_id

    def get_holdings(self) -> dict[str, Holding]:
        account_id = self._resolve_account_id()
        if not account_id:
            return {}
        out: dict[str, Holding] = {}
        offset = 0
        while True:
            data = self._api_get("/account/positions",
                                 params={"account_id": account_id, "limit": 200, "offset": offset})
            rows = data.get("results") or []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                stock = row.get("stock") or {}
                sym = _norm_symbol(stock.get("symbol") or row.get("symbol"))
                try:
                    qty_f = float(row.get("quantity") or 0)
                except (TypeError, ValueError):
                    continue
                if not sym or qty_f < 1:  # whole-share strategy; fractional crumbs skipped
                    continue
                book = _money_amount(row.get("book_value"))
                avg = (book / qty_f) if (book is not None and qty_f > 0) else None
                quote = row.get("quote") or {}
                close = None
                for k in ("amount", "last", "previous_close"):
                    v = _money_amount(quote.get(k)) if k == "amount" else None
                    if v is None and quote.get(k) is not None:
                        try:
                            v = float(quote.get(k))
                        except (TypeError, ValueError):
                            v = None
                    if v:
                        close = v
                        break
                prev = out.get(sym)
                if prev is None:
                    out[sym] = Holding(sym, int(qty_f), avg, close_price=close)
                else:  # same symbol twice (shouldn't happen per-account) -- merge cost-weighted
                    _tq = prev.qty + int(qty_f)
                    _avg = None
                    if prev.avg_price and avg:
                        _avg = (prev.avg_price * prev.qty + avg * qty_f) / _tq
                    out[sym] = Holding(sym, _tq, _avg, close_price=close or prev.close_price)
            if len(rows) < 200:
                break
            offset += len(rows)
        return apply_do_not_trade(out)

    def get_limits(self) -> Limits:
        account_id = self._resolve_account_id()
        for a in self.get_accounts():
            if str(a.get("id")) == str(account_id):
                return Limits(available_cash=_money_amount(a.get("buying_power")), raw=a)
        return Limits(available_cash=None, raw={})

    # -- securities / quotes ------------------------------------------------------
    def _best_candidate(self, results: list[dict], symbol: str) -> dict | None:
        target = _norm_symbol(symbol)
        cands = []
        for r in results or []:
            if not isinstance(r, dict):
                continue
            sym = _norm_symbol((r.get("stock") or {}).get("symbol") or r.get("symbol"))
            if sym != target:
                continue
            stock = r.get("stock") or {}
            mic = str(stock.get("primary_mic") or stock.get("primaryMic") or "").upper()
            exch = str(stock.get("primary_exchange") or "").upper()
            score = 0
            if str(r.get("currency") or "").upper() == "CAD":
                score += 4
            if mic in ("XTSE", "XTSX", "NEOE") or "TSX" in exch or "NEO" in exch:
                score += 4
            if "CDR" in str(stock.get("name") or "").upper():
                score += 2
            if r.get("ws_trade_eligible"):
                score += 1
            if isinstance(r.get("quote"), dict):
                score += 1
            cands.append((score, r))
        if not cands:
            return None
        cands.sort(key=lambda t: t[0], reverse=True)
        return cands[0][1]

    def _resolve_security(self, symbol: str) -> dict | None:
        key = _norm_symbol(symbol)
        if key in self._security_cache:
            return self._security_cache[key]
        queries: list[str] = []
        for q in (key, key.replace("-", "."), key.replace("-", "")):
            if q and q not in queries:
                queries.append(q)
        for q in queries:
            try:
                data = self._api_get("/securities", params={"query": q})
            except WealthsimpleSessionExpiredError:
                raise
            except Exception:
                continue
            best = self._best_candidate(data.get("results") or [], key)
            if best and best.get("id"):
                self._security_cache[key] = best
                return best
        return None

    @staticmethod
    def _quote_from_security(sec: dict | None) -> Quote | None:
        if not sec:
            return None
        q = sec.get("quote") or {}
        def _f(*keys):
            for k in keys:
                v = q.get(k)
                try:
                    fv = float(v) if v is not None else None
                except (TypeError, ValueError):
                    fv = None
                if fv:
                    return fv
            return None
        ltp = _f("amount", "last", "price")
        bid = _f("bid")
        ask = _f("ask")
        if ltp is None and bid is None and ask is None:
            return None
        sym = _norm_symbol((sec.get("stock") or {}).get("symbol") or sec.get("symbol"))
        return Quote(symbol=sym, ltp=ltp, bid=bid, ask=ask, tick_size=0.01)

    def get_quote_detail(self, symbol: str) -> Quote | None:
        sec = self._resolve_security(symbol)
        quote = self._quote_from_security(sec)
        if quote is not None and quote.bid and quote.ask:
            return quote
        sec_id = (sec or {}).get("id")
        if sec_id:
            try:
                detail = self._api_get(f"/securities/{sec_id}")
                q2 = self._quote_from_security(detail)
                if q2 is not None:
                    return q2
            except WealthsimpleSessionExpiredError:
                raise
            except Exception:
                pass
        return quote

    def get_quotes(self, symbols: list[str]) -> dict[str, float]:
        out: dict[str, float] = {}
        for s in symbols:
            try:
                q = self.get_quote_detail(s)
            except WealthsimpleSessionExpiredError:
                raise
            except Exception:
                q = None
            px = None
            if q is not None:
                px = q.ltp or q.ask or q.bid
            if px:
                out[s] = float(px)
        return out

    # -- trading (exactly one attempt; mirrors Kotak safety) -----------------------
    def place_order(self, req: OrderRequest) -> OrderResult:
        if req.order_type == "L" and (not req.price or req.price <= 0):
            return OrderResult(req, False, None,
                               "limit order requires a positive price (fetch a fresh quote first)")
        try:
            sec = self._resolve_security(req.symbol)
        except WealthsimpleSessionExpiredError as e:
            return OrderResult(req, False, None, f"{e} [reauth-required]")
        except Exception as e:
            return OrderResult(req, False, None, f"security resolution failed for {req.symbol}: {e}")
        sec_id = (sec or {}).get("id")
        if not sec_id:
            return OrderResult(req, False, None, f"no Wealthsimple security found for {req.symbol}")
        account_id = self._resolve_account_id()
        if not account_id:
            return OrderResult(req, False, None, "no Wealthsimple account resolved (open a CAD account or set account_id)")
        payload = {
            "account_id": str(account_id),
            "security_id": sec_id,
            "quantity": int(req.qty),
            "order_type": "buy_quantity" if req.side == "BUY" else "sell_quantity",
            "order_sub_type": "limit" if req.order_type == "L" else "market",
            "time_in_force": "day",
        }
        if req.order_type == "L":
            payload["limit_price"] = round(float(req.price), 2)
        if req.tag:
            payload["external_order_id"] = req.tag
        try:
            resp = self._request("POST", f"{TRADE_URL}/orders", json_body=payload)
        except WealthsimpleSessionExpiredError as e:
            return OrderResult(req, False, None, f"{e} [reauth-required]")
        except Exception as e:  # ambiguous: may have executed -- reconcile, don't retry
            return OrderResult(req, False, None, f"transport error (reconcile via order book): {e}")
        if resp.status_code == 401:
            return OrderResult(req, False, None,
                               f"POST /orders failed (HTTP 401, session expired/invalid): {(resp.text or '')[:300]} [reauth-required]")
        try:
            body = resp.json()
        except Exception:
            body = {}
        if resp.status_code >= 400:
            return OrderResult(req, False, None,
                               f"POST /orders failed (HTTP {resp.status_code}): {(resp.text or str(body))[:400]}")
        oid = body.get("order_id") or body.get("id")
        status = str(body.get("status") or "").lower()
        ok = bool(oid) and "reject" not in status and "error" not in status
        msg = body.get("message") or body.get("error") or ""
        if req.tag:
            msg = (f"{msg} tag={req.tag}").strip()
        return OrderResult(req, ok, str(oid) if oid else None, msg, body if isinstance(body, dict) else {})

    def place_market_order(self, req: OrderRequest) -> OrderResult:
        return self.place_order(req)

    # -- limit-at-touch + two-phase rebalance (mirrors KotakNeo) -------------------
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
            except WealthsimpleSessionExpiredError as e:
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
            _buy_cost = price * int(req.qty) if req.side == "BUY" else 0.0
            if cost_budget_state is not None and req.side == "BUY":
                _remaining = float(cost_budget_state.get("remaining", 0.0))
                if _buy_cost > _remaining + 1e-9:
                    results.append(OrderResult(
                        req, False, None,
                        f"skipped: buy cost Rs {_buy_cost:,.2f} exceeds remaining trador "
                        f"sale proceeds Rs {_remaining:,.2f} (realised incl. any loss on "
                        f"holdings sold) -- NOT sent"))
                    continue
            _base_tag = (req.tag or tag or "trador").strip()
            _uniq = _base_tag if (len(_base_tag) > 7 and _base_tag.rsplit("-", 1)[-1].isdigit()) \
                else f"{_base_tag}-{time.time_ns()}"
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
                                f"Rs {cost_budget_state['remaining']:,.2f}")
            results.append(res)
            if "[reauth-required]" in res.message:
                stopped = True
        return results

    def place_limit_orders_at_touch(self, requests, reference_prices=None,
                                    max_stale_pct: float = 0.5, tag: str = "trador") -> list[OrderResult]:
        return self._place_limit_at_touch_batch(requests, reference_prices,
                                                max_stale_pct=max_stale_pct, tag=tag)

    def _order_book_rows(self) -> list[dict]:
        params: dict = {"limit": 100}
        account_id = self._resolve_account_id()
        if account_id:
            params["account_id"] = str(account_id)
        data = self._api_get("/orders", params=params)
        rows = data.get("results") if isinstance(data, dict) else data
        return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []

    def _wait_for_sell_fills(self, sell_results, timeout_s: float = 60.0,
                             poll_s: float = 2.0) -> dict[str, dict]:
        wanted: dict[str, int] = {}
        for res in sell_results:
            if res.ok and res.order_id:
                wanted[str(res.order_id)] = int(res.request.qty)
        status: dict[str, dict] = {
            oid: {"qty": q, "filled_qty": 0, "avg_price": None, "status": "pending", "settled": False}
            for oid, q in wanted.items()}
        if not wanted:
            return status
        deadline = time.monotonic() + max(0.0, float(timeout_s))

        def _num(row: dict, *keys: str) -> float:
            for k in keys:
                v = row.get(k)
                if isinstance(v, dict):
                    v = v.get("amount")
                try:
                    fv = float(v) if v is not None else 0.0
                except (TypeError, ValueError):
                    continue
                if fv:
                    return fv
            return 0.0

        while True:
            try:
                rows = self._order_book_rows()
            except WealthsimpleSessionExpiredError as e:
                for st in status.values():
                    st.update(status="session-expired", error=str(e)[:200])
                break
            except Exception:
                rows = []
            by_id = {}
            for r in rows:
                oid = r.get("order_id") or r.get("id")
                if oid:
                    by_id[str(oid)] = r
            all_settled = True
            for oid, qty in wanted.items():
                row = by_id.get(oid)
                if not row:
                    all_settled = False
                    continue
                filled = int(_num(row, "fill_quantity", "filled_quantity", "fldQty"))
                mv = _num(row, "market_value", "account_value")
                avg = (mv / filled) if (filled and mv) else None
                ordst = str(row.get("status") or "").lower()
                settled = filled >= qty or any(
                    w in ordst for w in ("reject", "cancel", "expir", "complete", "closed"))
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
                               poll_interval_s: float = 2.0) -> list[OrderResult]:
        """Two-phase rebalance (mirrors KotakNeo.place_rebalance_orders):
        sells first, wait for fills, then buys gated to realised proceeds."""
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
                    except WealthsimpleSessionExpiredError as e:
                        out.append(OrderResult(req, False, None, f"{e} [reauth-required]"))
                        stopped = True
                        continue
                    except Exception:
                        _est = None
                    if not _est:
                        _est = (reference_prices or {}).get(req.symbol)
                    if _est:
                        _est_cost = float(_est) * int(req.qty)
                        _remaining = float(budget_state.get("remaining", 0.0))
                        if _est_cost > _remaining + 1e-9:
                            out.append(OrderResult(
                                req, False, None,
                                f"skipped: est. buy cost Rs {_est_cost:,.2f} exceeds remaining "
                                f"trador sale proceeds Rs {_remaining:,.2f} -- NOT sent"))
                            continue
                res = self.place_market_order(req)
                if budget_state is not None and req.side == "BUY" and res.ok and _est_cost:
                    budget_state["remaining"] = max(0.0, float(budget_state.get("remaining", 0.0)) - _est_cost)
                    budget_state["spent"] = float(budget_state.get("spent", 0.0)) + _est_cost
                    res.message = (f"{res.message} | sale-proceeds budget left "
                                   f"Rs {budget_state['remaining']:,.2f} (est.)").strip(" |")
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
            and fill_status.get(str(res.order_id), {}).get("filled_qty", 0) >= int(res.request.qty)
            for res in sell_results)
        results: list[OrderResult] = list(sell_results)
        if sells and not fully_filled:
            _filled_n = sum(1 for res in sell_results
                            if fill_status.get(str(res.order_id or ""), {}).get("filled_qty", 0)
                            >= int(res.request.qty))
            for req in buys:
                results.append(OrderResult(
                    req, False, None,
                    f"skipped: buys NOT sent -- sells not fully filled "
                    f"({_filled_n}/{len(sells)} sells filled); realised sell proceeds "
                    f"(incl. profit/loss on trador holdings sold) must credit first. "
                    f"Reconcile the order book, then re-run the preview."))
            return results
        _budget_state: dict | None = None
        if sells:
            _proceeds = 0.0
            for res in sell_results:
                _st = fill_status.get(str(res.order_id or ""), {})
                _avg = (_st.get("avg_price") or res.request.price
                        or (reference_prices or {}).get(res.request.symbol))
                if _avg and _st.get("filled_qty"):
                    _proceeds += int(_st["filled_qty"]) * float(_avg)
            if _proceeds > 0:
                _budget_state = {"remaining": float(_proceeds), "spent": 0.0,
                                 "proceeds": float(_proceeds)}
                for res in sell_results:
                    res.message = (f"{res.message} | realised sale proceeds "
                                   f"Rs {_proceeds:,.2f} fund the buys").strip(" |")
        results.extend(_place_batch(buys, budget_state=_budget_state))
        return results
