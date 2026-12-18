"""
Test Wealthsimple account fetching (brokers/wealthsimple.py) without
placing anything. Read-only: login/token refresh + GET /account/list
(+ holdings count for the resolved account).

Usage:
  python scripts/test_wealthsimple_accounts.py                 # saved dialog creds / WS_* env
  python scripts/test_wealthsimple_accounts.py --probe-transport  # client_credentials grant only (no user creds needed)

Credentials come from the Place-orders — Wealthsimple dialog (saved to
.streamlit/wealthsimple_creds.json, 0600) or WS_EMAIL / WS_PASSWORD /
WS_TOTP_SEED env vars. Output is sanitized: no tokens, passwords, or full
account numbers are printed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brokers.wealthsimple import WealthsimpleClient, load_creds_cache  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe-transport", action="store_true",
                    help="only test the unauthenticated client_credentials grant (Cloudflare/transport check)")
    ap.add_argument("--otp-code", default=None,
                    help="current 6-digit TOTP code (only needed for a fresh password login "
                         "when no seed/session is saved; expires in ~30s, never persisted)")
    args = ap.parse_args()

    if args.probe_transport:
        c = WealthsimpleClient(email="probe@example.com", password="probe")
        resp = c._token_post({"grant_type": "client_credentials", "scope": "read",
                              "client_id": c.client_id})
        try:
            body = resp.json()
        except Exception:
            body = {}
        print(f"client_credentials grant: HTTP {resp.status_code}, "
              f"has_access_token={bool(body.get('access_token'))}")
        if resp.status_code >= 400:
            print("body (truncated):", (resp.text or "")[:300])
        return 0 if resp.status_code < 400 else 1

    creds = load_creds_cache()
    email = creds.get("WS_EMAIL")
    print(f"saved creds on this host: email={'set' if email else 'MISSING'}, "
          f"password={'set' if creds.get('WS_PASSWORD') else 'MISSING'}, "
          f"totp_seed={'set' if creds.get('WS_TOTP_SEED') else 'not set'}")
    if not email and not __import__("os").environ.get("WS_EMAIL"):
        print("\nNo Wealthsimple credentials found. Enter them once via the app:")
        print("  Canada 500 universe -> Place orders (Wealthsimple) -> fill the form -> Connect")
        print("then re-run this script. (Or set WS_EMAIL/WS_PASSWORD/WS_TOTP_SEED env vars.)")
        return 2

    client = WealthsimpleClient(otp_code=args.otp_code)
    try:
        client.connect()
        print("connect: OK (session established/refreshed)")
    except Exception as e:
        print(f"connect: FAILED: {e}")
        return 1

    try:
        accounts = client.get_accounts()
    except Exception as e:
        print(f"get_accounts: FAILED: {e}")
        return 1
    print(f"accounts ({len(accounts)}):")
    for a in accounts:
        bp = a.get("buying_power") or {}
        print(f"  - id=…{str(a.get('id'))[-6:]} type={a.get('account_type')} "
              f"currency={a.get('base_currency')} status={a.get('status')} "
              f"buying_power={bp.get('amount')} {bp.get('currency')} "
              f"nickname={a.get('nickname')}")
    try:
        resolved = client._resolve_account_id()
        holdings = client.get_holdings()
        print(f"resolved account: …{str(resolved)[-6:]} | holdings positions: {len(holdings)}")
        for sym, h in list(sorted(holdings.items()))[:15]:
            print(f"  {sym}: qty={h.qty} avg={h.avg_price} close={h.close_price} do_not_trade={h.do_not_trade}")
    except Exception as e:
        print(f"holdings: FAILED: {e}")
        return 1
    print("ACCOUNTS TEST PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
