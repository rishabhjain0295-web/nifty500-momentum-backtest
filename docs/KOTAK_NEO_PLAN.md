# Kotak Neo connection + market order-list generation — plan

Status: Phase 1 (offline order-list generator) implemented. Phases 2–4
(read-only live connection → reconciliation → live placement) are designed
below but **not** implemented, and must not be enabled on the public
Streamlit Cloud deployment (see Security).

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

### Phase 2 — Read-only live connection (not implemented)
`neo_client.py` wrapping the official SDK: keyword-arg constructor
(`NeoAPI(consumer_key=..., environment="prod")` — positional args silently
mis-bind in v3), TOTP generated from the stored seed, MPIN validate,
scrip-master download/cache, holdings/positions/limits/quotes (real LTP
for order pricing). Credentials only from env/Streamlit secrets on a
**private/local** deployment. Verify with `environment` + read-only calls
first (holdings/limits), never place orders in this phase.

### Phase 3 — Reconciliation preview
Target (strategy) vs actual (Neo holdings API): order list regenerated
with live quotes, funds check (limits endpoint), one preview screen/page
with explicit user confirmation. This is where Phase 1's CSV gets
replaced by live quantities/prices.

### Phase 4 — Live placement (opt-in, guarded)
`place_market_orders()` behind: static-IP host check, per-order and
per-batch value caps, kill-switch env var, NO automatic retries on
/mutating/ calls, order-report reconciliation after each place
(`order_report` by GuiOrdId/`tag` parameter for idempotency tracking),
daily logout. Sells before buys optionally; partial-fill handling is
manual review, not auto-retry.

## Security rules (non-negotiable)

- Neo credentials (consumer key, TOTP seed, MPIN, tokens) live only in
  `.streamlit/secrets.toml` (gitignored) or env vars on a private/local
  deployment. **Never** in the public portal's database or code.
- No live placement from Streamlit Cloud (shared, non-whitelisted IP).
- Phase 1 order lists are estimates at last close — reprice before use.
