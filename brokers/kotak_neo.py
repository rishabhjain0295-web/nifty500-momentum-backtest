"""
Kotak Neo adapter (India, NSE/BSE cash) implementing brokers.base.BrokerClient.

Uses the OFFICIAL kotakneoapi SDK (neo_api_client) when available; falls
back to direct REST calls with the same endpoints when the SDK is not
installed (SDK needs Python >= 3.10; REST needs only `requests` + `pyotp`
for TOTP). Verified endpoints (Dec-2026, official SDK/docs):
  login : POST https://mis.kotaksecurities.com/login/1.0/tradeApiLogin
          POST https://mis.kotaksecurities.com/login/1.0/tradeApiValidate
          -> {token, sid, baseUrl}; all trading calls use dynamic baseUrl.
  place : POST {baseUrl}/quick/order/rule/ms/place  (jData form field)
  orders: GET  {baseUrl}/quick/user/orders ; history POST .../quick/order/history
  trades: GET  {baseUrl}/quick/user/trades
  pos   : GET  {baseUrl}/quick/user/positions
  hold  : GET  {baseUrl}/portfolio/v1/holdings   (data[].symbol/quantity)
  limits: POST {baseUrl}/quick/user/limits (jData seg/exch/prod; Net = cash)
  quotes: GET  {baseUrl}/script-details/1.0/quotes/... (access token)
  scrip master: GET {baseUrl}/script-details/1.0/masterscrip/file-paths

Safety: place_market_order makes exactly ONE HTTP attempt (no retries --
a timed-out response may still have executed; reconcile via order book).
Credentials come from the environment (NEO_* vars); this module never
reads Streamlit secrets itself and must never run on a shared cloud host
(SEBI requires API orders from a broker-whitelisted static IP).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

# Same calendar day only: Kotak sessions are daily (SEBI requires daily
# logout), so a cached session is discarded at local midnight / on logout.
KOTAK_SESSION_CACHE = Path(__file__).resolve().parent.parent / ".streamlit" / "kotak_session.json"
# Entered credentials are persisted locally (0600, gitignored) so reopening
# the dialog -- or restarting the app -- restores them instead of forcing a
# retype. They never leave this host.
KOTAK_CREDS_CACHE = Path(__file__).resolve().parent.parent / ".streamlit" / "kotak_creds.json"
_CRED_KEYS = ("NEO_CONSUMER_KEY", "NEO_MOBILE_NUMBER", "NEO_UCC", "NEO_TOTP_SEED", "NEO_MPIN")


def save_creds_cache(creds: dict) -> None:
    """Persist entered credentials (0600) for restore across reruns/restarts."""
    try:
        KOTAK_CREDS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: str(creds.get(k) or "") for k in _CRED_KEYS}
        KOTAK_CREDS_CACHE.write_text(json.dumps(payload))
        try:
            os.chmod(KOTAK_CREDS_CACHE, 0o600)
        except Exception:
            pass
    except Exception:
        pass  # best-effort; session_state copy still works


def load_creds_cache() -> dict:
    """Return persisted credentials (possibly empty) for form prefill."""
    try:
        if not KOTAK_CREDS_CACHE.exists():
            return {}
        payload = json.loads(KOTAK_CREDS_CACHE.read_text())
        return {k: str(payload.get(k) or "") for k in _CRED_KEYS}
    except Exception:
        return {}


def _normalize_identity(consumer_key=None, ucc=None, mobile=None) -> tuple[str, str, str]:
    """Canonical identity tuple used for the session fingerprint.

    CRITICAL: save and load must normalize identically. connect() saves
    with already-normalized values (trimmed key, uppercased UCC, digits-only
    +91 mobile) while a later restore may pass raw form input
    ('ab123', '+91 98765-43210') -- without this shared normalization the
    fingerprint mismatches and the valid same-day session is never adopted.
    """
    raw_mobile = str(mobile or "")
    digits = "".join(ch for ch in raw_mobile if ch.isdigit())
    if raw_mobile.strip().startswith("+"):
        norm_mobile = "+" + digits
    elif digits:
        norm_mobile = "+91" + digits.lstrip("0")
    else:
        norm_mobile = ""
    return (str(consumer_key or "").strip(),
            str(ucc or "").strip().upper(),
            norm_mobile)


def _session_fingerprint(consumer_key: str | None, ucc: str | None, mobile: str | None) -> str:
    raw = "|".join(_normalize_identity(consumer_key, ucc, mobile))
    return hashlib.sha256(raw.encode()).hexdigest()


def save_session_cache(session: dict, consumer_key=None, ucc=None, mobile=None) -> None:
    """Persist a validated session for same-day reuse across app reruns/restarts."""
    try:
        KOTAK_SESSION_CACHE.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            **session,
            "_saved_date": time.strftime("%Y-%m-%d"),
            "_fingerprint": _session_fingerprint(consumer_key, ucc, mobile),
        }
        KOTAK_SESSION_CACHE.write_text(json.dumps(payload))
    except Exception:
        pass  # cache is best-effort; in-memory session still works


def load_session_cache(consumer_key=None, ucc=None, mobile=None) -> dict | None:
    """Return today's cached session if it matches these credentials, else None."""
    try:
        if not KOTAK_SESSION_CACHE.exists():
            return None
        payload = json.loads(KOTAK_SESSION_CACHE.read_text())
        if payload.get("_saved_date") != time.strftime("%Y-%m-%d"):
            return None
        if payload.get("_fingerprint") != _session_fingerprint(consumer_key, ucc, mobile):
            return None
        return {"token": payload["token"], "sid": payload["sid"],
                "base_url": payload["base_url"]}
    except Exception:
        return None


def clear_session_cache() -> None:
    try:
        KOTAK_SESSION_CACHE.unlink()
    except Exception:
        pass

from brokers.base import Holding, Limits, OrderRequest, OrderResult, Quote

MIS_URL = "https://mis.kotaksecurities.com"
FIN_KEY = "neotradeapi"


def _force_ipv4() -> None:
    """Restrict DNS resolution to IPv4 for the rest of this process.

    Root cause of live-verified place-order 100008s: the dev machine has
    working IPv6 egress (2405:201:...) and Kotak hosts resolve AAAA
    records, so sessions were minted from the IPv6 address while the
    whitelist holds the IPv4 (Kotak: IPv4 supported now). Read APIs don't
    check IP, but order APIs reject with stCode 100008. Forcing AF_INET
    makes login + orders consistently egress via the whitelisted IPv4.
    Idempotent; only affects getaddrinfo resolution in this process.
    """
    import socket as _socket
    if getattr(_socket, "_nifty500_ipv4_only", False):
        return
    _orig = _socket.getaddrinfo

    def _v4(host, port, family=0, type=0, proto=0, flags=0):
        return _orig(host, port, _socket.AF_INET, type, proto, flags)

    _socket.getaddrinfo = _v4
    _socket._nifty500_ipv4_only = True  # type: ignore[attr-defined]


class KotakSessionExpiredError(RuntimeError):
    """The saved/current session was rejected (expired, logged out elsewhere,
    or bound to a different IP). Callers should discard the session and
    require a fresh TOTP+MPIN login instead of retrying the same call."""


class KotakNeoClient:
    """BrokerClient implementation for Kotak Securities (Neo TradeAPI)."""

    name = "kotak_neo"

    def __init__(self, consumer_key=None, mobile=None, ucc=None, mpin=None,
                 totp_seed=None, session=None):
        """session: pre-authenticated dict {token, sid, base_url} (skips login;
        mainly for tests). Otherwise credentials fall back to NEO_* env vars:
        NEO_CONSUMER_KEY, NEO_MOBILE_NUMBER, NEO_UCC, NEO_MPIN, NEO_TOTP_SEED."""
        # Precedence: explicit args > NEO_* env vars > persisted dialog
        # creds file (so the CLI works after a dialog login without env set).
        _disk = {}
        try:
            _disk = load_creds_cache()
        except Exception:
            pass
        self.consumer_key = consumer_key or os.environ.get("NEO_CONSUMER_KEY") or _disk.get("NEO_CONSUMER_KEY")
        self.mobile = mobile or os.environ.get("NEO_MOBILE_NUMBER") or _disk.get("NEO_MOBILE_NUMBER")
        self.ucc = ucc or os.environ.get("NEO_UCC") or _disk.get("NEO_UCC")
        self.mpin = mpin or os.environ.get("NEO_MPIN") or _disk.get("NEO_MPIN")
        self.totp_seed = totp_seed or os.environ.get("NEO_TOTP_SEED") or _disk.get("NEO_TOTP_SEED")
        self.session = session  # {"token":..., "sid":..., "base_url":...}
        self._sdk = None        # lazy official-SDK client (session-only use)

    # -- auth ---------------------------------------------------------------
    def connect(self) -> None:
        _force_ipv4()
        if self.session:
            return
        # Same-day reuse: if a validated session for these credentials was
        # cached earlier today, adopt it without a fresh TOTP+MPIN login.
        cached = load_session_cache(self.consumer_key, self.ucc, self.mobile)
        if cached:
            self.session = cached
            return
        missing = [n for n, v in [("NEO_CONSUMER_KEY", self.consumer_key),
                                  ("NEO_MOBILE_NUMBER", self.mobile),
                                  ("NEO_UCC", self.ucc), ("NEO_MPIN", self.mpin),
                                  ("NEO_TOTP_SEED", self.totp_seed)] if not v]
        if missing:
            raise RuntimeError(f"missing Kotak Neo credentials: {', '.join(missing)}")
        import pyotp
        import requests

        # Normalize the seed before handing it to pyotp: authenticator setup
        # screens often show it grouped with spaces/hyphens, and pasted values
        # may carry newlines or lowercase. pyotp is strict ("Non-base32 digit
        # found" on spaces, "Incorrect padding" on stray '='). Strip
        # whitespace/hyphens, uppercase, drop trailing padding, re-pad.
        _seed = "".join(str(self.totp_seed).split()).replace("-", "").upper().rstrip("=")
        _seed += "=" * (-len(_seed) % 8)
        try:
            totp = pyotp.TOTP(_seed).now()
        except Exception as e:
            raise RuntimeError(
                "Invalid TOTP secret seed: expected the long base32 setup key shown at "
                "Kotak TOTP Registration (letters/digits, usually 16+ chars) -- not the "
                "rotating 6-digit code. Check for stray characters, then retry. "
                f"({type(e).__name__}: {e})"
            ) from e
        # Normalize the identity fields the way Kotak expects them: mobile
        # with country code and no spaces, UCC uppercase, consumer key trimmed.
        # Shared normalization with the session fingerprint (see
        # _normalize_identity) so save/load fingerprints always agree.
        _ck, _ucc, _mobile = _normalize_identity(self.consumer_key, self.ucc, self.mobile)
        r = requests.post(f"{MIS_URL}/login/1.0/tradeApiLogin", timeout=30, headers={
            "Authorization": _ck, "neo-fin-key": FIN_KEY,
            "Content-Type": "application/json",
        }, json={"mobileNumber": _mobile, "ucc": _ucc, "totp": totp})
        if r.status_code >= 400:
            # Surface Kotak's own message -- raise_for_status alone hides it.
            raise RuntimeError(
                f"TOTP login rejected (HTTP {r.status_code}): {r.text[:400]} "
                "Check: consumer key = plain access token from Neo -> More -> Trade API "
                "(no 'Bearer ' prefix); mobile with +91 and no spaces; UCC is the "
                "5-char client code; TOTP seed is the setup key (not a 6-digit code) "
                "and device/server clock is synced (codes rotate every 30s)."
            )
        view = r.json().get("data") or {}
        if view.get("status") != "success" or not view.get("token"):
            raise RuntimeError(f"TOTP login failed: {r.text[:300]}")
        r2 = requests.post(f"{MIS_URL}/login/1.0/tradeApiValidate", timeout=30, headers={
            "Authorization": _ck, "neo-fin-key": FIN_KEY,
            "sid": view["sid"], "Auth": view["token"], "Content-Type": "application/json",
        }, json={"mpin": str(self.mpin).strip()})
        if r2.status_code >= 400:
            raise RuntimeError(
                f"MPIN validation rejected (HTTP {r2.status_code}): {r2.text[:400]} "
                "Check the 6-digit MPIN and retry with a fresh session."
            )
        trade = r2.json().get("data") or {}
        if trade.get("status") != "success" or not trade.get("baseUrl"):
            raise RuntimeError(f"MPIN validation failed: {r2.text[:300]}")
        self.session = {"token": trade["token"], "sid": trade["sid"],
                        "base_url": trade["baseUrl"].rstrip("/")}
        save_session_cache(self.session, _ck, _ucc, _mobile)

    def logout(self) -> None:
        # Best-effort: the SDK has logout(); REST session expiry is handled
        # server-side daily (SEBI requires daily logout -- call this).
        try:
            if self._sdk is not None:
                self._sdk.logout()
        except Exception:
            pass
        self.session = None
        self._sdk = None
        clear_session_cache()

    # -- transport ------------------------------------------------------------
    def _headers(self, include_consumer_key: bool = False) -> dict:
        headers = {"Sid": self.session["sid"], "Auth": self.session["token"],
                   "neo-fin-key": FIN_KEY, "Content-Type": "application/x-www-form-urlencoded",
                   # Pin IPv4 discovery on every request where supported by
                   # requests/urllib3 (see _force_ipv4). Without this, dual-
                   # stack hosts mint sessions from the IPv6 egress, which
                   # can never match an IPv4 static-IP whitelist ->
                   # place-order 100008 while reads still work.
                   "User-Agent": "NeoSDK-Python/3.0.14", "Accept": "application/json"}
        if include_consumer_key and self.consumer_key:
            # Official SDK sends Authorization:<consumer_key> on order
            # placement alongside Auth/Sid (services/order.py). Docs show
            # session-only, but live 100008s suggest the order gateway may
            # expect it too -- mirror the SDK exactly for order calls.
            headers["Authorization"] = str(self.consumer_key).strip()
        return headers

    def _raise_for_status(self, r, what: str) -> None:
        """Raise with Kotak's response body (not just the status line), so
        424s and friends are diagnosable from the UI. Auth failures (401 /
        'invalid session' / 'session ip doesnt match') raise
        KotakSessionExpiredError so callers can demand re-authentication
        instead of surfacing a dead session as a generic HTTP error."""
        if r.status_code >= 400:
            body = (r.text or "")[:500]
            lowered = body.lower()
            if r.status_code == 401 or "invalid session" in lowered or "session ip" in lowered:
                raise KotakSessionExpiredError(
                    f"{what} failed (HTTP {r.status_code}, session expired/invalid): {body}"
                )
            raise RuntimeError(f"{what} failed (HTTP {r.status_code}): {body}")

    def _get(self, path: str, retry_424: bool = True) -> dict:
        import requests
        r = requests.get(f"{self.session['base_url']}{path}", headers=self._headers(),
                         timeout=30)
        # 424 Failed Dependency is Kotak's documented transient upstream
        # failure on the session's data-centre host -- one retry after a
        # short pause; reads are idempotent so this is safe.
        if r.status_code == 424 and retry_424:
            time.sleep(3)
            return self._get(path, retry_424=False)
        self._raise_for_status(r, f"GET {path}")
        return r.json()

    def _post_jdata(self, path: str, payload: dict, retry_424: bool = True,
                    include_consumer_key: bool = False) -> dict:
        import requests
        r = requests.post(f"{self.session['base_url']}{path}",
                          headers=self._headers(include_consumer_key=include_consumer_key),
                          timeout=30, data={"jData": json.dumps(payload)})
        if r.status_code == 424 and retry_424:
            time.sleep(3)
            return self._post_jdata(path, payload, retry_424=False,
                                    include_consumer_key=include_consumer_key)
        self._raise_for_status(r, f"POST {path}")
        return r.json()

    # -- queries ---------------------------------------------------------------
    def get_holdings(self) -> dict[str, Holding]:
        from brokers.do_not_trade import apply_do_not_trade

        try:
            resp = self._get("/portfolio/v1/holdings")
        except KotakSessionExpiredError:
            raise
        except RuntimeError as e:
            # Kotak reports HTTP 424 with "No holdings found for this client
            # <UCC>" when the demat is simply empty -- that is a valid empty
            # portfolio (preview = buy the whole target from flat), not a
            # failure. Verified live 2026-12-18.
            if "no holdings found" in str(e).lower():
                return {}
            raise
        rows = resp.get("data") or []
        if isinstance(rows, dict):  # defensive: some shapes nest the list
            rows = rows.get("holdings") or rows.get("data") or []
        out = {}
        # (do_not_trade flags applied at return below)
        for row in rows:
            if not isinstance(row, dict):
                continue
            sym = str(row.get("symbol") or row.get("tradingSymbol") or "").strip()
            qty_raw = row.get("quantity", row.get("qty", 0))
            try:
                qty = int(float(qty_raw or 0))
            except (TypeError, ValueError):
                continue
            if sym and qty:
                avg = row.get("averagePrice", row.get("avgPrice"))
                close_raw = row.get("closingPrice", row.get("ltp", row.get("last_price")))
                try:
                    close_price = float(close_raw) if close_raw not in (None, "") else None
                except (TypeError, ValueError):
                    close_price = None
                out[sym] = Holding(sym, qty,
                                   float(avg) if avg is not None else None,
                                   close_price=close_price if close_price and close_price > 0 else None)
        return apply_do_not_trade(out)

    def get_limits(self) -> Limits:
        resp = self._post_jdata("/quick/user/limits",
                                {"seg": "ALL", "exch": "ALL", "prod": "ALL"})
        data = resp if isinstance(resp, dict) else {}
        net = data.get("Net") or (data.get("data") or {}).get("Net")
        return Limits(available_cash=float(net) if net is not None else None, raw=data if isinstance(data, dict) else {})

    # -- scrip master (symbol -> instrument token), cached per day ----------
    @staticmethod
    def _scrip_cache_path(segment: str) -> Path:
        return (KOTAK_SESSION_CACHE.parent / "kotak_scrip"
                / f"{segment}_{time.strftime('%Y%m%d')}.csv")

    def _scrip_token_map(self, segment: str = "nse_cm") -> dict[str, str]:
        """symbol (bare, e.g. RELIANCE) -> instrument token, from today's
        scrip-master CSV (downloaded once per day via the file-paths API,
        consumer-key auth only -- no session needed)."""
        cache = self._scrip_cache_path(segment)
        if cache.exists():
            try:
                import io as _io
                import pandas as _pd
                df = _pd.read_csv(_io.BytesIO(cache.read_bytes()), low_memory=False)
                df.columns = [str(c).strip() for c in df.columns]
                name_col = next((c for c in df.columns if c.lower() == "psymbolname"), None)
                # The instrument token is pSymbol (first column of the real
                # nse_cm master: RELIANCE -> 2885). There is NO
                # pContractToken column -- looking for one silently produced
                # an empty map and zero quotes (found 2026-12-18).
                tok_col = next((c for c in df.columns if c.lower() == "psymbol"), None) \
                    or next((c for c in df.columns if "contracttoken" in c.lower()), None)
                if name_col and tok_col:
                    return {str(r[name_col]).strip().upper(): str(r[tok_col]).strip()
                            for _, r in df.iterrows() if str(r[name_col]).strip()}
            except Exception:
                pass
        import requests
        # Quotes/scrip-master live on the PROD gateway domain, NOT the
        # session's data-centre base_url (per official SDK get_domain()):
        # calling e22/.../script-details/... returns
        # "Consumer key ... is invalid" (verified live 2026-12-18).
        r = requests.get(f"{MIS_URL}/script-details/1.0/masterscrip/file-paths",
                         headers={"Authorization": str(self.consumer_key).strip(),
                                  "Content-Type": "application/x-www-form-urlencoded"}, timeout=30)
        if r.status_code >= 400:  # fall back to the session host shape just in case
            r = requests.get(f"{self.session['base_url']}/script-details/1.0/masterscrip/file-paths",
                             headers={"Authorization": str(self.consumer_key).strip(),
                                      "Content-Type": "application/x-www-form-urlencoded"}, timeout=30)
        if r.status_code == 424 and "consumer key" in (r.text or "").lower():
            raise RuntimeError(
                "Kotak rejected the consumer key on the market-data service "
                f"(HTTP 424): {r.text[:300]} Login/holdings/limits/orders accept this "
                "key, but quotes/scrip-master reject EVERY credential variant we tried "
                "(consumer key on both hosts, Auth/Sid, session JWT) -- this is a "
                "key-entitlement issue on Kotak's side. If you regenerated the TradeAPI "
                "app, paste the CURRENT app token; otherwise report 'Consumer key is "
                "invalid' on script-details (login works) to neo.api@kotak.com. "
                "Limit-at-touch will stop safely until quotes work; Market orders "
                "remain available during market hours."
            )
        self._raise_for_status(r, "GET scrip-master file paths")
        files = (r.json().get("data") or {}).get("filesPaths") or []
        match = next((f for f in files if segment.lower() in str(f).lower()), None)
        if not match:
            raise RuntimeError(f"scrip master: no file for segment {segment} in {files}")
        import requests as _rq
        csv_resp = _rq.get(match, timeout=60, headers={"User-Agent": "nifty500-backtest/1.0"})
        csv_resp.raise_for_status()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(csv_resp.content)
        return self._scrip_token_map(segment)

    # -- quotes -----------------------------------------------------------------
    @staticmethod
    def _to_float(v) -> float | None:
        try:
            f = float(v)
            return f if f > 0 else None
        except (TypeError, ValueError):
            return None

    def _scrip_token_map_fallback(self) -> dict[str, str]:
        """Token map without the scrip-master download, for when the
        market-data service rejects the consumer key (live-verified:
        'Consumer key ... is invalid' 424 on every host/header variant
        while login/holdings/limits accept the same key).

        Source: tokens extracted from our OWN holdings payload (instrumentToken
        per held symbol) -- covers held names only. Symbols without a
        token simply get no live quote and the touch-placement batch
        stops safely on them."""
        out: dict[str, str] = {}
        try:
            for row in (self._get("/portfolio/v1/holdings").get("data") or []):
                if not isinstance(row, dict):
                    continue
                sym = str(row.get("symbol") or "").strip().upper()
                tok = row.get("instrumentToken") or row.get("instrument_token")
                if sym and tok:
                    out[sym] = str(tok)
        except Exception:
            pass
        return out

    def get_quote_detail(self, symbol: str) -> Quote | None:
        """Fresh top-of-book for one symbol via the REST quotes endpoint
        (consumer-key auth only, per official SDK): GET
        {base_url}/script-details/1.0/quotes/neosymbol/nse_cm|<token>/all.
        Bid/ask parsed defensively across known field spellings; missing
        sides fall back to LTP (a crossed/empty book yields None sides)."""
        try:
            token_map = self._scrip_token_map("nse_cm")
        except Exception:
            token_map = {}
        token = token_map.get(str(symbol).upper())
        if not token:
            token = self._scrip_token_map_fallback().get(str(symbol).upper())
        if not token:
            return None
        import requests
        # Literal "|" separator per the official SDK (only non-delimiter
        # characters get URL-encoded there); keep the path identical.
        # Host: prod gateway domain like the SDK (session e22 host rejects
        # the consumer key for quotes -- verified live), with the session
        # host as fallback.
        path = (f"/script-details/1.0/quotes/neosymbol/"
                f"nse_cm|{token}/all")
        _qh = {"Authorization": str(self.consumer_key).strip(),
               "Content-Type": "application/x-www-form-urlencoded"}
        r = requests.get(f"{MIS_URL}{path}", headers=_qh, timeout=30)
        if r.status_code >= 400:  # session-host fallback (shape varies by DC)
            _alt = requests.get(f"{self.session['base_url']}{path}", headers=_qh, timeout=30)
            if _alt.status_code < 400:
                r = _alt
        self._raise_for_status(r, f"GET quotes {symbol}")
        body = r.json()
        rows = body if isinstance(body, list) else (body.get("data") or [])
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            ltp = self._to_float(row.get("ltp") or row.get("last_price") or row.get("lastTradedPrice"))
            bid = self._to_float(row.get("bp") or row.get("buy_price") or row.get("bid")
                                 or row.get("best_bid") or row.get("bq_price"))
            ask = self._to_float(row.get("sp") or row.get("sell_price") or row.get("ask")
                                 or row.get("best_ask") or row.get("sq_price"))
            depth = row.get("depth") or {}
            if bid is None and isinstance(depth, dict):
                for side_key in ("buy", "b"):
                    lvl = (depth.get(side_key) or [{}])[0] if isinstance(depth.get(side_key), list) and depth.get(side_key) else {}
                    if isinstance(lvl, dict):
                        bid = self._to_float(lvl.get("price"))
                        break
            if ask is None and isinstance(depth, dict):
                for side_key in ("sell", "s"):
                    lvl = (depth.get(side_key) or [{}])[0] if isinstance(depth.get(side_key), list) and depth.get(side_key) else {}
                    if isinstance(lvl, dict):
                        ask = self._to_float(lvl.get("price"))
                        break
            if ltp is None and bid and ask:
                ltp = (bid + ask) / 2.0
            if bid is None:
                bid = ltp
            if ask is None:
                ask = ltp
            if ltp is None and bid is None and ask is None:
                continue
            return Quote(symbol=str(symbol), ltp=ltp, bid=bid, ask=ask)
        return None

    def get_quotes(self, symbols: list[str]) -> dict[str, float]:
        """LTP per symbol (batched, <=50/call per Kotak's limit; falls back
        to per-symbol detail calls when tokens are unavailable). Empty dict
        on any failure -- callers fall back to local closes."""
        try:
            token_map = self._scrip_token_map("nse_cm")
        except Exception:
            token_map = self._scrip_token_map_fallback()
        out: dict[str, float] = {}
        todo = [s for s in symbols if str(s).upper() in token_map]
        import requests
        for i in range(0, len(todo), 50):
            chunk = todo[i:i + 50]
            neo = ",".join(f"nse_cm|{token_map[str(s).upper()]}" for s in chunk)
            try:
                _qh = {"Authorization": str(self.consumer_key).strip(),
                       "Content-Type": "application/x-www-form-urlencoded"}
                r = requests.get(
                    f"{MIS_URL}/script-details/1.0/quotes/neosymbol/{neo}/ltp",
                    headers=_qh, timeout=30)
                if r.status_code >= 400:
                    r = requests.get(
                        f"{self.session['base_url']}/script-details/1.0/quotes/neosymbol/{neo}/ltp",
                        headers=_qh, timeout=30)
                self._raise_for_status(r, "GET quotes (batch)")
                rows = r.json()
                rows = rows if isinstance(rows, list) else (rows.get("data") or [])
                by_token = {}
                for row in rows if isinstance(rows, list) else []:
                    if isinstance(row, dict):
                        tok = str(row.get("exchange_token") or row.get("tk") or row.get("instrument_token") or "")
                        px = self._to_float(row.get("ltp") or row.get("last_price"))
                        if tok and px:
                            by_token[tok] = px
                for s in chunk:
                    px = by_token.get(token_map[str(s).upper()])
                    if px:
                        out[s] = px
            except KotakSessionExpiredError:
                raise
            except Exception:
                continue
        return out

    def _sdk_client(self):
        try:
            from neo_api_client import NeoAPI
        except Exception:
            return None
        if self._sdk is None:
            self._sdk = NeoAPI(consumer_key=self.consumer_key, environment="prod")
            self._sdk.api_client.configuration.edit_token = self.session["token"]
            self._sdk.api_client.configuration.edit_sid = self.session["sid"]
        return self._sdk

    @staticmethod
    def _sdk_quotes_to_dict(resp) -> dict[str, float]:
        out = {}
        for row in (resp or {}).get("data") or []:
            sym = row.get("trdSym") or row.get("sym")
            ltp = row.get("ltp") or row.get("last_price")
            if sym and ltp:
                out[str(sym).removesuffix("-EQ")] = float(ltp)
        return out

    # -- trading (exactly one attempt; see module docstring) -------------------
    def place_order(self, req: OrderRequest) -> OrderResult:
        if req.order_type == "L":
            if not req.price or req.price <= 0:
                return OrderResult(req, False, None,
                                   "limit order requires a positive price (fetch a fresh quote first)")
            _pt, _pr = "L", f"{req.price:.2f}"
        else:
            _pt, _pr = "MKT", "0"
        payload = {
            "am": "NO", "dq": "0", "es": req.exch, "mp": "0", "pc": req.product,
            "pf": "N", "pr": _pr, "pt": _pt, "qt": str(req.qty), "rt": req.validity,
            "tp": "0", "ts": f"{req.symbol}-EQ",
            "tt": "B" if req.side == "BUY" else "S",
            # Official SDK sends os=ORDER_SOURCE ("NEOTRADEAPI"); mirror it
            # exactly for order placement (docs curl example omits `os`).
            # NOTE: Kotak treats `ig` (tag) as a client order id -- reusing
            # the same tag in one session is rejected ("Client OrderID
            # already exists", stCode 32, verified live). Callers must pass
            # a UNIQUE tag per order (e.g. trador-<symbol>-<side>-<nanos>).
            "ig": req.tag or "", "os": "NEOTRADEAPI",
        }
        try:
            resp = self._post_jdata("/quick/order/rule/ms/place", payload,
                                    include_consumer_key=True)
        except KotakSessionExpiredError as e:
            # Session was rejected before any order could be acked -- not
            # ambiguous execution; surface it so the caller forces re-auth.
            return OrderResult(req, False, None, f"{e} [reauth-required]")
        except Exception as e:  # ambiguous: may have executed -- reconcile, don't retry
            return OrderResult(req, False, None, f"transport error (reconcile via order book): {e}")
        ok = str(resp.get("stat", "")).lower() == "ok" and bool(resp.get("nOrdNo"))
        return OrderResult(req, ok, str(resp.get("nOrdNo") or "") or None,
                           resp.get("emsg") or resp.get("message") or "", resp)

    def place_market_order(self, req: OrderRequest) -> OrderResult:
        return self.place_order(req)

    def _place_limit_at_touch_batch(
        self,
        requests: list[OrderRequest],
        reference_prices: dict[str, float] | None = None,
        max_stale_pct: float = 0.5,
        tag: str = "trador",
        cost_budget_state: dict | None = None,
    ) -> list[OrderResult]:
        """Sequential limit-at-touch placement for ONE batch (low-level).

        Live rebalances should go through place_rebalance_orders(), which
        adds sells-first fill sequencing on top of this batch primitive.

        For each order IN SEQUENCE: fetch a FRESH quote right before
        sending, price BUY at the best ask / SELL at the best bid (rounded
        to the 0.05 tick aggressively: buys up, sells down), then place
        exactly once. If the touch deviates > max_stale_pct from the
        reference (preview/local-close) price, or no quote is available,
        the batch STOPS (remaining orders reported as skipped) rather
        than trading off a stale fallback price. A session-expiry result
        also stops the batch immediately.

        Note: at-touch limits can remain open/unfilled if the touch moves
        away -- reconcile in the order book; they are DAY orders.
        """
        import math

        tick = 0.05
        results: list[OrderResult] = []
        stopped = False
        for req in requests:
            if stopped:
                results.append(OrderResult(
                    req, False, None,
                    "skipped: batch stopped (stale/missing quote or session expiry on an earlier order)"))
                continue
            quote = None
            try:
                quote = self.get_quote_detail(req.symbol)
            except KotakSessionExpiredError as e:
                results.append(OrderResult(req, False, None, f"{e} [reauth-required]"))
                stopped = True
                continue
            except Exception as e:
                quote = None
                _quote_err = str(e)
            else:
                _quote_err = ""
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
            if req.side == "BUY":
                price = math.ceil(touch / tick - 1e-9) * tick
            else:
                price = math.floor(touch / tick + 1e-9) * tick
            price = round(price, 2)
            # Sale-proceeds budget (buys only, set by place_rebalance_orders):
            # a buy whose touch cost exceeds the remaining realised sell
            # proceeds is NOT sent -- smaller later buys may still fit.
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
            # Per-order unique tag (Kotak ig = client order id; a reused tag
            # is rejected stCode 32 -- verified live). Caller-supplied tags
            # are honoured only if already unique-looking; default to
            # trador-<symbol>-<side>-<nanos> derived from the given base tag.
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

    def place_limit_orders_at_touch(
        self,
        requests: list[OrderRequest],
        reference_prices: dict[str, float] | None = None,
        max_stale_pct: float = 0.5,
        tag: str = "trador",
    ) -> list[OrderResult]:
        """Sequential limit-at-touch batch (back-compatible primitive).

        Prefer place_rebalance_orders() for a full sell->buy rebalance:
        it places sells first, waits for their fills/proceeds, and only
        then sends buys.
        """
        return self._place_limit_at_touch_batch(requests, reference_prices,
                                                max_stale_pct=max_stale_pct, tag=tag)

    def _order_book_rows(self) -> list[dict]:
        resp = self._get("/quick/user/orders")
        rows = resp.get("data") if isinstance(resp, dict) else resp
        if isinstance(rows, dict):
            rows = rows.get("orders") or rows.get("data") or []
        return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []

    def _wait_for_sell_fills(
        self,
        sell_results: list[OrderResult],
        timeout_s: float = 60.0,
        poll_s: float = 2.0,
    ) -> dict[str, dict]:
        """Poll (read-only) the order book until every acknowledged sell is
        filled/terminal or the timeout passes. Returns
        {order_id: {qty, filled_qty, avg_price, status, settled}}."""
        wanted: dict[str, int] = {}
        for res in sell_results:
            if res.ok and res.order_id:
                wanted[str(res.order_id)] = int(res.request.qty)
        status: dict[str, dict] = {
            oid: {"qty": q, "filled_qty": 0, "avg_price": None,
                  "status": "pending", "settled": False}
            for oid, q in wanted.items()
        }
        if not wanted:
            return status
        deadline = time.monotonic() + max(0.0, float(timeout_s))

        def _num(row: dict, *keys: str) -> float:
            for k in keys:
                try:
                    v = float(row.get(k) or 0)
                except (TypeError, ValueError):
                    continue
                if v:
                    return v
            return 0.0

        while True:
            try:
                rows = self._order_book_rows()
            except KotakSessionExpiredError as e:
                for st in status.values():
                    st.update(status="session-expired", error=str(e)[:200])
                break
            except Exception:
                rows = []  # transient read failure: keep polling till deadline
            by_id = {str(r.get("nOrdNo")): r for r in rows if r.get("nOrdNo")}
            all_settled = True
            for oid, qty in wanted.items():
                row = by_id.get(oid)
                if not row:
                    all_settled = False
                    continue
                filled = int(_num(row, "fldQty", "filledQty", "qtyTraded", "tradedQty"))
                avg = _num(row, "avgPrc", "avgPrice", "averagePrice")
                ordst = str(row.get("ordSt") or row.get("status") or row.get("stat") or "").lower()
                settled = filled >= qty or any(
                    w in ordst for w in ("reject", "cancel", "expir", "complete", "closed"))
                status[oid].update(filled_qty=filled,
                                   avg_price=avg or None,
                                   status=ordst or "unknown",
                                   settled=settled)
                if not settled:
                    all_settled = False
            if all_settled or time.monotonic() >= deadline:
                break
            time.sleep(max(0.01, min(float(poll_s or 0.01),
                                     max(0.0, deadline - time.monotonic()))))
        return status

    def place_rebalance_orders(
        self,
        requests: list[OrderRequest],
        *,
        use_limit_touch: bool = True,
        reference_prices: dict[str, float] | None = None,
        max_stale_pct: float = 0.5,
        tag: str = "trador",
        sell_fill_timeout_s: float = 60.0,
        poll_interval_s: float = 2.0,
    ) -> list[OrderResult]:
        """Two-phase rebalance execution: SELLS first, wait for fills, BUYS.

        Sells are placed first (limit-at-touch at the best bid, or market).
        Their order-book fills are then polled (read-only) until every
        acknowledged sell is fully filled or terminal. BUYs are sent ONLY
        after all sells have fully filled, so realised sell proceeds --
        the actual fill value of the previous trador holdings sold,
        including any profit over avg cost, or reduced by any loss --
        are credited in the broker margin before the buys are checked.
        Buys are then gated to those proceeds: each buy's cost at its
        fresh touch price (estimated from a fresh quote for market
        style) must fit within the remaining proceeds budget, otherwise
        that buy is skipped (not sent) and smaller later buys may still
        fit. If sells do not fully fill within the timeout (or a sell
        was not acknowledged), buys are NOT sent and are reported as
        skipped: never assume proceeds that have not actually filled.

        Every order is still attempted exactly once (polling is read-only;
        no order retries). Results are returned sells-first, then buys.
        """
        sells = [r for r in requests if r.side == "SELL"]
        buys = [r for r in requests if r.side != "SELL"]

        def _place_batch(batch: list[OrderRequest],
                         budget_state: dict | None = None) -> list[OrderResult]:
            if use_limit_touch:
                return self._place_limit_at_touch_batch(
                    batch, reference_prices, max_stale_pct=max_stale_pct, tag=tag,
                    cost_budget_state=budget_state)
            out: list[OrderResult] = []
            stopped = False
            for req in batch:
                if stopped:
                    out.append(OrderResult(
                        req, False, None,
                        "skipped: batch stopped (session expiry on an earlier order)"))
                    continue
                # Market buys cannot be priced pre-trade exactly, so gate on
                # a fresh-quote ask estimate against the proceeds budget.
                _est_cost: float | None = None
                if budget_state is not None and req.side == "BUY":
                    _est = None
                    try:
                        _q = self.get_quote_detail(req.symbol)
                        _est = _q.ask if _q else None
                    except KotakSessionExpiredError as e:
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
                    budget_state["remaining"] = max(
                        0.0, float(budget_state.get("remaining", 0.0)) - _est_cost)
                    budget_state["spent"] = float(budget_state.get("spent", 0.0)) + _est_cost
                    res.message = (f"{res.message} | sale-proceeds budget left "
                                   f"Rs {budget_state['remaining']:,.2f} (est.)").strip(" |")
                out.append(res)
                if "[reauth-required]" in (res.message or ""):
                    stopped = True
            return out

        sell_results = _place_batch(sells)
        fill_status = self._wait_for_sell_fills(
            sell_results, timeout_s=sell_fill_timeout_s, poll_s=poll_interval_s)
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
        # Realised proceeds from the filled sells (actual avg fill prices;
        # fall back to the sell limit price / preview reference). Buys must
        # stay within this -- a loss-making exit shrinks it, a profit grows it.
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
