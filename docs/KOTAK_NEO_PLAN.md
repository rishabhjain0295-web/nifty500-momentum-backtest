# Kotak Neo connection + market order-list generation — plan

Status: broker abstraction + Phase 1 + Phase 2/4 Kotak adapter implemented
(India NSE/BSE cash only, via `brokers/` package). Live placement remains
guarded behind `--execute` and must only run from a static-IP-whitelisted
host — never on the public Streamlit Cloud deployment (see Security).

## Research summary (verified Dec-2026)

- **Official SDK:** `kotakneoapi` on PyPI (GitHub Kotak-Neo/kotak-neo-python,
  v3.x, MIT). Requires **Python ≥ 3.10** (the deployed app runs 3.11;
  the local dev venv here is 3.9 — Phase 2+ work needs a ≥3.10 env).
  The SDK makes exactly one HTTP call per mutating operation (no automatic
  retry on order placement — deliberate, avoids duplicate orders).
- **Auth (2-step, daily):** TradeAPI consumer key from NEO app
  (More → Trade API → API Dashboard) → `totp_login(mobile, ucc, totp)` →
  `totp_validate(mpin)` → trade token + sid + a **dynamic baseUrl** that
  must be used for all subsequent calls. TOTP is a live 30-second code;
  programmatically it needs the TOTP seed (exported at registration)
  stored as a secret — never the authenticator codes themselves.
  SEBI standards also require API sessions to be logged out daily.
- **Orders:** `POST {baseUrl}/quick/order/rule/ms/place`, form field
  `jData` JSON: `es:"nse_cm"`, `pc:"CNC"`, `pt:"MKT"`, `qt:<qty>`,
  `ts:"<SYMBOL>-EQ"`, `tt:"B"|"S"`, `rt:"DAY"`, price `0` for market.
  Trading symbols come from the daily scrip master.
- **SEBI retail-algo framework (effective 01-Apr-2026):** API order
  placement requires a **broker-whitelisted static IP** mapped to the API
  key (updateable at most once/week), orders tagged as algo, ≤10 orders/sec
  below the registration threshold. Consequence: placement must originate
  from a static-IP-whitelisted host (user's machine/VPS). A shared cloud
  IP (Streamlit Cloud) cannot comply — the public deployment must stay
  generate/review-only.

## Phases

### Phase 1 — Offline order list (done)
`order_list_engine.py` + `scripts/generate_order_list.py`: target holdings
from the same momentum logic as the app (last completed rebalance) diffed
against current holdings (manual CSV or empty), sized at latest raw close,
equal-weight, floor-to-affordable quantity. Output CSV columns:
`symbol, trading_symbol, side, qty, est_price, est_value, reason`
(BUY/SELL, CNC, DAY, MKT). No credentials, no network trading calls.

### Phase 2 — Read-only live connection (implemented: `brokers/kotak_neo.py`)
Broker-agnostic interface in `brokers/base.py` (BrokerClient protocol:
connect/logout/get_holdings/get_limits/get_quotes/place_market_order);
Kotak adapter uses the official SDK when importable, else direct REST
(same verified endpoints; TOTP via pyotp from NEO_TOTP_SEED). `brokers/manual.py`
is the offline adapter (CSV holdings, local closes, never sends) — the
default for the public deployment. Additional brokers (Zerodha, Upstox…)
plug in by implementing the protocol; strategy code is unchanged.
Credentials only from NEO_* env vars on a **private/local** deployment.

### Phase 3 — Reconciliation preview (implemented in the CLI)
`scripts/generate_order_list.py --broker kotak_neo` (preview default):
target vs live holdings, limits/cash display, live-quote prices when
available (local-close fallback), order list CSV. No orders sent.

### Phase 4 — Live placement (implemented, guarded)
`--execute` places each order exactly once (no retries — ambiguous
transport errors are reported for manual reconciliation via the order
book), with the order `tag` echoed back for tracking; daily logout in
`finally`. Remaining hardening before unattended use: static-IP check,
per-order/batch caps, kill-switch env var, post-place order-report
reconciliation loop. Sells are ordered first (fund the buys);
partial-fill handling stays manual review, not auto-retry.

## Security rules (non-negotiable)

- Neo credentials (consumer key, TOTP seed, MPIN, tokens) live only in
  `.streamlit/secrets.toml` (gitignored) or env vars on a private/local
  deployment. **Never** in the public portal's database or code.
- No live placement from Streamlit Cloud (shared, non-whitelisted IP).
- Phase 1 order lists are estimates at last close — reprice before use.
