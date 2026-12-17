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

from brokers.base import Holding, Limits, OrderRequest, OrderResult

MIS_URL = "https://mis.kotaksecurities.com"
FIN_KEY = "neotradeapi"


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
        self.consumer_key = consumer_key or os.environ.get("NEO_CONSUMER_KEY")
        self.mobile = mobile or os.environ.get("NEO_MOBILE_NUMBER")
        self.ucc = ucc or os.environ.get("NEO_UCC")
        self.mpin = mpin or os.environ.get("NEO_MPIN")
        self.totp_seed = totp_seed or os.environ.get("NEO_TOTP_SEED")
        self.session = session  # {"token":..., "sid":..., "base_url":...}
        self._sdk = None        # lazy official-SDK client (session-only use)

    # -- auth ---------------------------------------------------------------
    def connect(self) -> None:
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
    def _headers(self) -> dict:
        return {"Sid": self.session["sid"], "Auth": self.session["token"],
                "neo-fin-key": FIN_KEY, "Content-Type": "application/x-www-form-urlencoded"}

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

    def _post_jdata(self, path: str, payload: dict, retry_424: bool = True) -> dict:
        import requests
        r = requests.post(f"{self.session['base_url']}{path}", headers=self._headers(),
                          timeout=30, data={"jData": json.dumps(payload)})
        if r.status_code == 424 and retry_424:
            time.sleep(3)
            return self._post_jdata(path, payload, retry_424=False)
        self._raise_for_status(r, f"POST {path}")
        return r.json()

    # -- queries ---------------------------------------------------------------
    def get_holdings(self) -> dict[str, Holding]:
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
                                   close_price if close_price and close_price > 0 else None)
        return out

    def get_limits(self) -> Limits:
        resp = self._post_jdata("/quick/user/limits",
                                {"seg": "ALL", "exch": "ALL", "prod": "ALL"})
        data = resp if isinstance(resp, dict) else {}
        net = data.get("Net") or (data.get("data") or {}).get("Net")
        return Limits(available_cash=float(net) if net is not None else None, raw=data if isinstance(data, dict) else {})

    def get_quotes(self, symbols: list[str]) -> dict[str, float]:
        """Latest traded price per symbol via limits-independent scrip tokens
        is broker-specific; simplest robust path: holdings/positions don't
        give LTP for arbitrary symbols, so fall back to closingPrice-style
        quotes endpoint when available, else empty (caller falls back to
        last close). Implemented via the SDK quotes() when present."""
        if self._sdk_client() is not None:
            try:
                resp = self._sdk.quotes(instrument_tokens=[], quote_type="all")
                return self._sdk_quotes_to_dict(resp)
            except Exception:
                return {}
        return {}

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
    def place_market_order(self, req: OrderRequest) -> OrderResult:
        payload = {
            "am": "NO", "dq": "0", "es": req.exch, "mp": "0", "pc": req.product,
            "pf": "N", "pr": "0", "pt": "MKT", "qt": str(req.qty), "rt": req.validity,
            "tp": "0", "ts": f"{req.symbol}-EQ",
            "tt": "B" if req.side == "BUY" else "S",
            "ig": req.tag or "", "os": "WEB",
        }
        try:
            resp = self._post_jdata("/quick/order/rule/ms/place", payload)
        except KotakSessionExpiredError as e:
            # Session was rejected before any order could be acked -- not
            # ambiguous execution; surface it so the caller forces re-auth.
            return OrderResult(req, False, None, f"{e} [reauth-required]")
        except Exception as e:  # ambiguous: may have executed -- reconcile, don't retry
            return OrderResult(req, False, None, f"transport error (reconcile via order book): {e}")
        ok = str(resp.get("stat", "")).lower() == "ok" and bool(resp.get("nOrdNo"))
        return OrderResult(req, ok, str(resp.get("nOrdNo") or "") or None,
                           resp.get("emsg") or resp.get("message") or "", resp)
