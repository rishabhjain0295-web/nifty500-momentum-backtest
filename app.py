"""
Interactive portal for the Nifty 500 momentum backtest.

Run with:
    streamlit run app.py

Lets you customise the number of stocks held, the rebalancing period, and
the trailing-return lookback period (plus skip period, min price filter,
and whether to enforce point-in-time index membership), and see the
resulting strategy performance vs. the benchmark update live -- the
Nifty 500 by default, or the matched US index (S&P 500 for the S&P 500
universe, NASDAQ-100 for NASDAQ-100, Nifty 100 for Nifty 100; every other
universe keeps the Nifty 500 benchmark, as before). The page is split into
Performance (default), All trades, Portfolio and Data coverage tabs, with
Place orders / Refresh data as strategy actions above them. Portfolio holds
the full live momentum ranker plus Current holdings (annotated with rank/zone
from the backtest's own last rebalance). The Place orders dialog shows live
holdings -> target quantities -> exact orders in one table.

Rebalancing frequency is itself customizable -- Monthly (the original
mode, hold 1-12 months, lookback 1-24 months) or Weekly (hold 1-6 weeks,
lookback 4-104 weeks). Weekly mode re-derives the whole strategy on a
weekly price grid (see backtest_engine.load_prices' freq param) rather
than just rebalancing a monthly ranking more often. The GOLDBEES regime
filter is monthly-only for now -- its 150/55 lookback windows are
calibrated in months and aren't auto-converted to weeks.

Optionally overlays one Direct Growth mutual fund scheme (see
backtest_engine.MUTUAL_FUNDS) alongside the Nifty 500 benchmark, in the
KPIs, equity curve, and drawdown chart -- a hand-picked list of well-known
funds, not exhaustive or AUM-ranked.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backtest_engine import (
    INDEX_DIR,
    MUTUAL_FUNDS,
    UNIVERSES,
    apply_execution_lag,
    apply_stoploss,
    benchmark_file_for_universe,
    benchmark_label_for_universe,
    build_trade_log,
    compute_momentum_ranking,
    compute_trailing_volatility,
    load_wide_daily_field,
    drop_incomplete_periods,
    ebitda_qoq_growth,
    ensure_mutual_fund_data,
    ensure_stock_data,
    currency_for_universe,
    default_min_price_for_universe,
    ensure_stock_data_for_universe,
    is_ca_universe,
    is_merged_universe,
    is_non_india_universe,
    is_us_universe,
    perf_stats,
    refresh_stock_data_for_universe,
    run_backtest,
    stocks_dir_for_universe,
    yearly_table,
)
import db_public
from brokers import get_broker
from brokers.base import OrderRequest
from leverage_engine import apply_mtf_leverage
from order_list_engine import build_order_list
from streamlit_cache import (
    _save_freq_choice,
    _save_min_price_choice,
    _save_portfolio_size_choice,
    _save_universe_filter_choice,
    _save_start_capital_choice,
    _save_universe_choice,
    cached_load_benchmark,
    cached_load_ca_debt_ratios,
    cached_load_ebitda_wide,
    cached_load_in_debt_ratios,
    cached_load_daily_prices,
    cached_load_gold,
    cached_load_membership,
    cached_load_mutual_fund_nav,
    cached_load_current_universe,
    cached_load_prices,
    cached_load_universe_df,
    cached_load_universe_symbols,
    sync_freq_widget,
    sync_min_price_widget,
    sync_portfolio_size_widget,
    sync_universe_filter_widget,
    sync_start_capital_widget,
    sync_universe_widget,
)
from tax_cost_engine import CostParams, TaxParams, simulate_costs_and_taxes

# Header/tab title reflect the selected universe (session_state is updated by
# the Universe selectbox below -- keyed "universe_select", SHARED across the
# Backtest / SIP / Swing / Broker Holdings pages so the last-selected universe
# carries over when navigating -- so on the rerun that a universe change triggers,
# this reads the new selection; first load defaults to Nifty 500).
_universe_for_title = st.session_state.get("universe_select", "Nifty 500")
if _universe_for_title not in UNIVERSES:
    _universe_for_title = "Nifty 500"
st.set_page_config(page_title=f"{_universe_for_title} Momentum Backtest", layout="wide")

with st.spinner("Fetching price data (first run only)..."):
    ensure_stock_data()
    ensure_mutual_fund_data()


def fmt_pct(x: float) -> str:
    return "-" if pd.isna(x) else f"{x:.2%}"


def fmt_ratio(x: float) -> str:
    return "-" if pd.isna(x) else f"{x:.2f}"


def rank_annotations(rankings_history, n_stocks: int, hold_rank: int) -> dict[str, dict[str, object]]:
    """Rank + zone from the ranking the backtest ALREADY computed.

    No compute_momentum_ranking call here: rankings_history comes straight
    out of run_backtest(..., return_rankings=True). Used to annotate the
    Current holdings table and the order preview; the separate full ranker
    lives in the Portfolio tab.
    """
    if not rankings_history:
        return {}
    out: dict[str, dict[str, object]] = {}
    for pos, sym in enumerate(rankings_history[-1][1].index, start=1):
        zone = "BUY" if pos <= n_stocks else "HOLD" if pos <= hold_rank else "SELL"
        out[str(sym)] = {"rank": pos, "zone": zone}
    return out


def _connected_broker_holdings(universe_label: str):
    """Live broker holdings dict if a broker is connected, else (None, label, err).

    "Connected" = a client in session_state (set by the Place-orders dialogs
    or the Broker Holdings page, whose sessions are shared), or a saved
    session/credentials on this host restored once per browser session
    (Kotak: same-day disk session validated with a holdings call, like its
    dialog; SnapTrade: saved creds + connect(), like Broker Holdings).
    Results are cached
    in session_state for 60s (the Refresh button / order execution clears
    the cache) so slider drags don't hammer the broker API.
    """
    if is_us_universe(universe_label) or is_merged_universe(universe_label):
        return None, "", None
    _is_ca = is_ca_universe(universe_label)
    _client_key = "snap_client" if _is_ca else "kotak_client"
    _label = "SnapTrade (Wealthsimple)" if _is_ca else "Kotak Neo"
    _cache_key = "current_holdings_broker_cache"
    client = st.session_state.get(_client_key)
    if client is None and not st.session_state.get(f"broker_restore_tried_{_client_key}"):
        # One restore attempt per browser session (saved creds/session on
        # this host, same sources the dialogs and Broker Holdings page
        # use) -- after that, "connected" means a client in session_state.
        st.session_state[f"broker_restore_tried_{_client_key}"] = True
        try:
            if _is_ca:
                from brokers.snaptrade import load_creds_cache as _snap_creds
                _disk = _snap_creds()
                if _disk.get("ST_CLIENT_ID"):
                    client = get_broker(
                        "snaptrade", client_id=_disk.get("ST_CLIENT_ID"),
                        consumer_key=_disk.get("ST_CONSUMER_KEY"),
                        user_id=_disk.get("ST_USER_ID") or None,
                        user_secret=_disk.get("ST_USER_SECRET") or None,
                        account_id=_disk.get("ST_ACCOUNT_ID") or None,
                        mode=_disk.get("ST_MODE") or "personal")
                    client.connect()
                    st.session_state[_client_key] = client
            else:
                from brokers.kotak_neo import (
                    clear_session_cache as _k_clear,
                    load_creds_cache as _k_creds,
                    load_session_cache as _k_sess,
                )
                _disk = _k_creds()
                _sess = _k_sess(_disk.get("NEO_CONSUMER_KEY"), _disk.get("NEO_UCC"),
                                _disk.get("NEO_MOBILE_NUMBER"))
                if _sess:
                    client = get_broker(
                        "kotak_neo", consumer_key=_disk.get("NEO_CONSUMER_KEY"),
                        mobile=_disk.get("NEO_MOBILE_NUMBER"), ucc=_disk.get("NEO_UCC"),
                        mpin=_disk.get("NEO_MPIN"), totp_seed=_disk.get("NEO_TOTP_SEED"),
                        session=_sess)
                    client.get_holdings()  # validation call
                    st.session_state[_client_key] = client
        except Exception as _e:
            client = None
            if not _is_ca and ("KotakSessionExpiredError" in type(_e).__name__
                               or "session" in str(_e).lower()):
                try:
                    from brokers.kotak_neo import clear_session_cache as _k_clear2
                    _k_clear2()
                except Exception:
                    pass
    if client is None:
        return None, _label, None
    # Place-orders dialog open (show flag still set on runs where the dialog
    # was actually called): the dialog owns all broker calls then. Making
    # our own holdings call here too doubles API pressure (429s) and any
    # failure must never evict the shared client the dialog is using.
    if st.session_state.get("show_kotak_dialog"):
        _dc = st.session_state.get(_cache_key) or {}
        if _dc.get("client_key") == _client_key and _dc.get("holdings") is not None:
            return _dc["holdings"], _dc.get("label") or _label, None
        return None, _label, None
    _acct = ""
    if _is_ca:
        try:
            _acct = str(client._resolve_account_id() or "")
        except Exception:
            _acct = ""
    _now = pd.Timestamp.now().timestamp()
    _cached = st.session_state.get(_cache_key) or {}
    if (_cached.get("client_key") == _client_key and _cached.get("acct") == _acct
            and _cached.get("holdings") is not None
            and _now - float(_cached.get("at", 0)) < 60):
        return _cached["holdings"], _cached.get("label") or _label, None
    try:
        _holdings = client.get_holdings()
    except Exception as _e:
        # NEVER evict the shared session client here: transient failures
        # (429 rate-limit, network blips) are routine and the Place-orders
        # dialog owns auth eviction via its force-reauth paths. Evicting
        # here bounced the dialog back to its auth form on any click and,
        # with restore-once-per-session, stranded the user until a manual
        # Save & Test. Serve the stale cache if we have one instead.
        _stale = st.session_state.get(_cache_key) or {}
        if _stale.get("client_key") == _client_key and _stale.get("holdings") is not None:
            return _stale["holdings"], _stale.get("label") or _label, None
        return None, _label, (f"{_label} holdings fetch failed ({_e}) — showing the "
                              "strategy target instead; will retry on next sync.")
    if _is_ca:
        try:
            for _a in client.get_accounts():
                if str(_a.get("id")) == _acct and _acct:
                    _label = client.account_label(_a)
                    break
        except Exception:
            pass
    st.session_state[_cache_key] = {
        "client_key": _client_key, "acct": _acct, "at": _now,
        "holdings": _holdings, "label": _label,
    }
    return _holdings, _label, None


def holdings_to_orders_view(all_holdings: dict, excluded: set[str], target: list[str],
                            orders: pd.DataFrame, rank_info: dict[str, dict[str, object]],
                            ccy: str) -> pd.DataFrame:
    """ONE table: live holdings -> target portfolio -> exact orders to queue.

    Replaces the old separate "your holdings" and "orders" tables in the
    broker dialogs. Target qty is derived from the order delta, so the row
    shows both where you are and where this rebalance would put you.
    """
    target_set = {str(s) for s in target}
    by_symbol = {str(r.symbol): r for r in orders.itertuples()}
    approx_w = f"~{100.0 / len(target_set):.2f}" if target_set else ""
    rows: list[dict[str, object]] = []
    for sym in sorted(set(all_holdings) | target_set):
        h = all_holdings.get(sym)
        # Exact fractional units when the broker reports them (SnapTrade);
        # whole-share qty otherwise (Kotak). Display-only: order qtys in
        # the preview already carry the fractional amounts for Canada.
        cur_qty = (float(h.units) if getattr(h, "units", None) is not None
                   else int(h.qty)) if h is not None else 0
        o = by_symbol.get(sym)
        tagged = sym in excluded
        in_target = sym in target_set
        if o is not None:
            _oq = float(o.qty)
            _oq_disp = int(_oq) if _oq.is_integer() else round(_oq, 4)
            tgt_qty = cur_qty + (_oq_disp if o.side == "BUY" else -_oq_disp)
            if isinstance(tgt_qty, float):
                tgt_qty = round(tgt_qty, 4)
                if tgt_qty.is_integer():
                    tgt_qty = int(tgt_qty)
            action = str(o.side)
            order_qty = _oq_disp
            est_price = (f"{ccy} {float(o.est_price):,.2f}"
                         if float(o.est_price or 0) > 0 else "unknown")
            est_value = (f"{ccy} {float(o.est_value):,.0f}"
                         if float(o.est_value or 0) > 0 else "unknown")
            weight = f"{float(o.weightage_pct):.2f}" if in_target else ""
        elif tagged:
            tgt_qty, action, order_qty, est_price, est_value, weight = (
                cur_qty, "DO NOT TRADE", 0, "", "", "")
        elif in_target:
            tgt_qty, action, order_qty = cur_qty, "HOLD", 0
            est_price = est_value = ""
            weight = approx_w
        else:
            tgt_qty, action, order_qty = 0, "—", 0
            est_price = est_value = weight = ""
        r = rank_info.get(sym, {})
        rows.append({
            "Symbol": sym,
            "Current qty": cur_qty,
            "Target qty": tgt_qty,
            "Rank": r.get("rank", ""),
            "Zone": r.get("zone", ""),
            "Action": action,
            "Order qty": order_qty,
            "Est price": est_price,
            "Est value": est_value,
            "Target wt %": weight,
            "Do not trade": tagged,
        })
    df = pd.DataFrame(rows, columns=[
        "Symbol", "Current qty", "Target qty", "Rank", "Zone", "Action",
        "Order qty", "Est price", "Est value", "Target wt %", "Do not trade",
    ])
    priority = {"SELL": 0, "BUY": 1, "HOLD": 2, "DO NOT TRADE": 3, "NO PRICE": 4, "—": 5}
    df["_p"] = df["Action"].map(priority).fillna(9)
    return df.sort_values(["_p", "Symbol"]).drop(columns="_p").reset_index(drop=True)


def render_holdings_orders_table(view: pd.DataFrame, editor_key: str) -> set[str]:
    """Render the single holdings->orders editor; return newly tagged symbols."""
    edited = st.data_editor(
        view, key=editor_key, hide_index=True, width="stretch",
        height=min(420, 80 + 34 * len(view)),
        column_config={
            "Symbol": st.column_config.TextColumn(disabled=True),
            "Current qty": st.column_config.NumberColumn(disabled=True),
            "Target qty": st.column_config.NumberColumn(disabled=True),
            "Rank": st.column_config.TextColumn(disabled=True),
            "Zone": st.column_config.TextColumn(disabled=True),
            "Action": st.column_config.TextColumn(disabled=True),
            "Order qty": st.column_config.NumberColumn(disabled=True),
            "Est price": st.column_config.TextColumn(disabled=True),
            "Est value": st.column_config.TextColumn(disabled=True),
            "Target wt %": st.column_config.TextColumn(disabled=True),
            "Do not trade": st.column_config.CheckboxColumn(default=False),
        },
    )
    return {str(r["Symbol"]).strip().upper()
            for _, r in edited.iterrows() if bool(r["Do not trade"])}


st.title(f"{_universe_for_title} Momentum Backtest")


def _clear_kotak_dialog_flag() -> None:
    # on_dismiss callback: closing the dialog (X) clears the open-flag so a
    # later rerun (index change, reload) cannot resurrect the popup.
    st.session_state["show_kotak_dialog"] = False
    st.session_state["kotak_dialog_rerun_token"] = False


@st.dialog("Place orders — Kotak Neo", width="large", on_dismiss=_clear_kotak_dialog_flag)
def _kotak_orders_dialog(target, asof_date, n_stocks, capital, rank_info=None):
    """Connect-to-Kotak + preview + execute flow (India universes only).

    Credentials are asked HERE (the popup) and remembered in this browser
    session (st.session_state["kotak_creds"]) so a failed login/expired
    session never makes the user retype them -- on auth failure the dialog
    restores the entered values, shows the error, and requires a fresh
    Connect (re-auth). Initial prefill also honours NEO_* env / local
    [kotak_neo] secrets. Entering credentials + Connect establishes
    today's session; the preview (target vs LIVE holdings) then builds
    automatically -- no separate generate step; execution needs the
    explicit static-IP confirmation.
    Requires this host's public IP whitelisted with Kotak
    (More -> Trade API -> Add IP)."""
    from brokers.kotak_neo import (
        KotakSessionExpiredError,
        clear_session_cache,
        load_creds_cache,
        load_session_cache,
        save_creds_cache,
    )

    # Consume any one-shot rerun token on entry (see the main-page gate):
    # dialog-internal reruns set it so a full-app rerun reopens THIS dialog
    # exactly once, while external reruns (index change, page reload) find
    # it consumed/False and must not resurrect the popup.
    st.session_state["kotak_dialog_rerun_token"] = False

    def _dialog_rerun() -> None:
        st.session_state["show_kotak_dialog"] = True
        st.session_state["kotak_dialog_rerun_token"] = True
        st.rerun()

    st.caption(
        "Target = current holdings above (after the last completed rebalance). "
        "Entered credentials are saved on this host (gitignored, 0600) and "
        "restored when you reopen this dialog; a valid same-day session is "
        "restored too — re-authentication is only required when Kotak "
        "rejects it. This host's public IP must be whitelisted in Kotak Neo "
        "-> More -> Trade API -> Add IP (session is bound to that IP)."
    )

    def _force_reauth(message: str) -> None:
        """Discard the dead session (memory + today-cache) and bounce back
        to the credential form, with the entered values restored."""
        _c = st.session_state.pop("kotak_client", None)
        try:
            if _c is not None:
                _c.session = None
        except Exception:
            pass
        clear_session_cache()
        st.session_state.pop("kotak_preview", None)
        st.session_state["kotak_auth_error"] = message
        _dialog_rerun()

    client = st.session_state.get("kotak_client")
    if client is None:
        # Restore-first: if a validated same-day session exists on disk for
        # the remembered/persisted credentials, adopt it (validated with a
        # live holdings call) instead of forcing a fresh TOTP+MPIN login.
        # _saved merges browser-session creds over the on-disk creds file.
        _disk_creds = load_creds_cache()
        _saved = {**_disk_creds, **(st.session_state.get("kotak_creds") or {})}
        _secrets = {}
        try:
            _secrets = dict(st.secrets.get("kotak_neo", {}))
        except Exception:
            pass

        def _prefill(env_key):
            # Last entered (session/disk) values win over env/secrets defaults.
            return str(_saved.get(env_key) or _secrets.get(env_key) or "")

        _restored_session = load_session_cache(
            _prefill("NEO_CONSUMER_KEY"), _prefill("NEO_UCC"), _prefill("NEO_MOBILE_NUMBER"))
        if _restored_session:
            try:
                _restored = get_broker(
                    "kotak_neo",
                    consumer_key=_prefill("NEO_CONSUMER_KEY"),
                    mobile=_prefill("NEO_MOBILE_NUMBER"),
                    ucc=_prefill("NEO_UCC"),
                    mpin=_prefill("NEO_MPIN"),
                    totp_seed=_prefill("NEO_TOTP_SEED"),
                    session=_restored_session,
                )
                _restored.get_holdings()  # validation call (empty demat -> {} is fine)
                st.session_state["kotak_client"] = _restored
                st.session_state["kotak_creds"] = _saved
                _dialog_rerun()
            except KotakSessionExpiredError as _exp:
                clear_session_cache()
                st.session_state["kotak_auth_error"] = (
                    f"Saved session was rejected — please re-authenticate. {_exp}")
            except Exception:
                # Transient/other failure validating the saved session:
                # keep the file (a later retry may succeed) but fall through
                # to the credential form with values restored.
                st.caption("Could not validate the saved session just now — reconnect below if needed.")
        client = st.session_state.get("kotak_client")
    if client is None:

        if st.session_state.get("kotak_auth_error"):
            st.error(st.session_state.pop("kotak_auth_error"))
            st.caption("Your entered details have been restored below — fix what's needed and Connect again (re-auth).")
        with st.form("kotak_connect_form"):
            _r1c1, _r1c2 = st.columns(2)
            with _r1c1:
                consumer_key = st.text_input(
                    "Consumer key (access token)", value=_prefill("NEO_CONSUMER_KEY"),
                    type="password",
                    help="Neo app/web -> More -> Trade API -> API Dashboard -> Create Application.")
            with _r1c2:
                ucc = st.text_input("UCC / client code", value=_prefill("NEO_UCC"),
                                    help="5-char client code (Profile section in the Neo app).")
            _r2c1, _r2c2 = st.columns(2)
            with _r2c1:
                mobile = st.text_input("Registered mobile (+91...)", value=_prefill("NEO_MOBILE_NUMBER"))
            with _r2c2:
                mpin = st.text_input("MPIN (6-digit trading PIN)", value=_prefill("NEO_MPIN"),
                                     type="password")
            totp_seed = st.text_input(
                "TOTP secret seed", value=_prefill("NEO_TOTP_SEED"), type="password",
                help="The setup key shown when you registered TOTP with Google Authenticator "
                     "(not the rotating 6-digit codes).")
            submitted = st.form_submit_button("Connect to Kotak Neo", width="stretch")
        if submitted:
            # Remember exactly what was entered BEFORE attempting auth, so
            # any failure (400/401/wrong field) restores it for correction
            # instead of forcing a full retype -- in this browser session
            # AND on disk (0600), surviving app restarts too.
            _entered = {
                "NEO_CONSUMER_KEY": consumer_key.strip(),
                "NEO_MOBILE_NUMBER": mobile.strip(),
                "NEO_UCC": ucc.strip(),
                "NEO_TOTP_SEED": totp_seed.strip(),
                "NEO_MPIN": mpin.strip(),
            }
            st.session_state["kotak_creds"] = _entered
            save_creds_cache(_entered)
            try:
                client = get_broker(
                    "kotak_neo", consumer_key=consumer_key.strip(), mobile=mobile.strip(),
                    ucc=ucc.strip(), mpin=mpin.strip(), totp_seed=totp_seed.strip(),
                )
                client.connect()
                st.session_state["kotak_client"] = client
                st.session_state.pop("kotak_preview", None)
                st.success("Connected. Session valid for today only.")
                _dialog_rerun()
            except Exception as e:
                st.session_state["kotak_auth_error"] = f"Connect failed: {e}"
                _dialog_rerun()
        return

    # Connected: preview against live holdings, then guarded execution.
    st.success("Connected to Kotak Neo.")
    if st.button("Disconnect / logout", width="stretch"):
        try:
            client.logout()
        except Exception:
            pass
        st.session_state.pop("kotak_client", None)
        st.session_state.pop("kotak_preview", None)
        _dialog_rerun()
        return

    # Auto-build the preview as soon as we're connected -- no manual
    # "Generate" step: the diff vs LIVE holdings is built the moment the
    # dialog opens (and right after a fresh Connect). It rebuilds only when
    # the cached preview is missing/stale for the current
    # (target, as-of, universe) key; the Place orders button and
    # do-not-trade tag changes invalidate the cache, so reopening or
    # retagging always re-diffs against live holdings.
    # Sizing uses HOLDINGS VALUE ONLY (see below) -- demat cash/limits and
    # the trade-log `capital` argument are deliberately NOT used here.
    _preview_key = (tuple(target), str(asof_date), universe_label)
    _cached_preview = st.session_state.get("kotak_preview")
    if _cached_preview is None or _cached_preview.get("key") != _preview_key:
        with st.spinner("Building preview vs your live Kotak holdings..."):
            try:
                _holdings = client.get_holdings()
                # "Do not trade" tags (persisted; LIQUIDBEES seeded): excluded
                # from the diff entirely -- no sells, qty doesn't offset buys.
                _excluded = {s for s, h in _holdings.items() if getattr(h, "do_not_trade", False)}
                current = {s: h.qty for s, h in _holdings.items() if s not in _excluded}
                all_syms = sorted(set(target) | set(current))
                live_q = client.get_quotes(all_syms)
                # Per-symbol price merge: live quote -> local latest close ->
                # broker holding closePrice. Held names outside the local
                # dataset (LIQUIDBEES, recent listings) price off the broker
                # row instead of aborting the whole preview.
                close_wide = load_wide_daily_field("Close", stocks_dir_for_universe(universe_label))
                last_c = close_wide.ffill().iloc[-1].dropna().to_dict()
                prices = {}
                for s in all_syms:
                    p = live_q.get(s) or last_c.get(s)
                    if not p:
                        h = _holdings.get(s)
                        p = h.close_price if h is not None else None
                    if p:
                        prices[s] = float(p)
                # Sizing capital = value of current TRADEABLE holdings only
                # (do-not-trade names excluded), at preview prices. Cash /
                # limits balances are never consulted: sells fund buys
                # within the holdings themselves.
                _holdings_value = sum(prices[s] * q for s, q in current.items() if s in prices)
                # Unrealised P&L already inside that market-value capital
                # (vs avg cost) -- it becomes realised buy funding when the
                # sells fill at execution (see place_rebalance_orders).
                _unrealised_pnl = sum(
                    (prices[s] - float(_holdings[s].avg_price)) * q
                    for s, q in current.items()
                    if s in prices and _holdings.get(s) is not None
                    and _holdings[s].avg_price)
                if _holdings_value <= 0:
                    st.warning("No priced holdings to size buys from — this preview sizes orders "
                               "from holdings value only and does not use available cash.")
                _built_orders, _unpriced_targets = build_order_list(
                    target, current, prices, float(_holdings_value), return_unpriced=True,
                    excluded_symbols=_excluded)
                if _unpriced_targets:
                    st.warning(f"No reference price for target symbols (excluded from orders): {_unpriced_targets}")
                _unpriced_exits = sorted(s for s in current if s not in target and s not in prices)
                if _unpriced_exits:
                    st.warning(f"Held symbols with no reference price will be fully sold at market "
                               f"(est. value unknown): {_unpriced_exits}")
                st.session_state["kotak_preview"] = {
                    "orders": _built_orders, "target": target, "asof": asof_date,
                    "holdings_value": float(_holdings_value),
                    "unrealised_pnl": float(_unrealised_pnl),
                    "excluded": sorted(_excluded),
                    "excluded_holdings": _holdings,
                    "key": _preview_key,
                }
            except KotakSessionExpiredError as e:
                _force_reauth(f"Session expired/rejected — please reconnect. {e}")
            except Exception as e:
                st.error(f"Preview failed: {e}")
                if st.button("Retry preview", width="stretch", type="primary"):
                    st.session_state.pop("kotak_preview", None)
                    _dialog_rerun()
                return

    preview = st.session_state.get("kotak_preview")
    if preview is None:
        st.caption("Building preview vs your live Kotak holdings...")
        return
    # --- ONE table: live holdings -> target -> exact orders to queue ----------
    _all_holdings = preview.get("excluded_holdings") or {}
    _tagged = set(preview.get("excluded") or [])
    orders = preview["orders"]
    buy_v = float(orders.loc[orders["side"] == "BUY", "est_value"].sum()) if len(orders) else 0.0
    sell_v = float(orders.loc[orders["side"] == "SELL", "est_value"].sum()) if len(orders) else 0.0
    _net = buy_v - sell_v
    # Holdings-only sizing: no demat cash/limits anywhere in this preview.
    _holdings_value = float(preview.get("holdings_value") or 0.0)
    _unrealised_pnl = float(preview.get("unrealised_pnl") or 0.0)
    st.divider()
    st.markdown("**Current holdings → target portfolio — orders ready to queue**")
    st.caption("Tick “Do not trade” on any row to exclude it from the diff and all future "
               "previews. Target qty comes from the same sizing that produced the orders.")
    _view = holdings_to_orders_view(
        _all_holdings, _tagged, preview["target"], orders, rank_info or {}, _ccy)
    if len(_view):
        _new_tags = render_holdings_orders_table(_view, "kotak_holdings_orders_editor")
        if _new_tags != _tagged:
            from brokers.do_not_trade import save_do_not_trade

            save_do_not_trade(_new_tags)
            st.session_state.pop("kotak_preview", None)
            st.info("Tags saved — rebuilding preview...")
            _dialog_rerun()
    else:
        st.caption("No holdings or target symbols to show.")
    _missing_tags = sorted(_tagged - set(_all_holdings) - set(preview["target"]))
    if _missing_tags:
        st.caption(f"Do-not-trade (not held / not in target): {', '.join(_missing_tags)}")
    _m1, _m2, _m3, _m4 = st.columns(4)
    _m1.metric("Holdings base", f"{_ccy} {_holdings_value:,.0f}")
    _m2.metric("Sell proceeds", f"{_ccy} {sell_v:,.0f}")
    _m3.metric("Buy cost", f"{_ccy} {buy_v:,.0f}")
    _m4.metric("Net after trades", f"{_ccy} {_net:,.0f}")
    st.caption(f"Unrealised P&L in the base: {_ccy} {_unrealised_pnl:,.0f} · "
               f"target as of {preview['asof'].date()} · cash ignored.")
    if _net > 0:
        st.caption(f"Buys exceed sell proceeds by {_ccy} {_net:,.0f} vs the holdings base "
                   "(e.g. unpriced exits sold at market, or price moves) — this preview does not use cash to cover it.")
    if len(orders):
        st.download_button("Download order list (CSV)",
                           orders.to_csv(index=False).encode("utf-8"),
                           file_name=f"order_list_{preview['asof'].date()}.csv", mime="text/csv")
    else:
        st.success("Portfolio already matches the target — no orders needed.")
        return
    order_type_choice = st.radio(
        "Execution style",
        ["Limit at touch (recommended)", "Market"],
        index=0, horizontal=True,
        help="Limit at touch = priced at the top of the book from a FRESH quote fetched "
             "immediately before sending (sells at best bid, buys at best ask, "
             "tick-rounded), one by one, stopping the batch if a quote is missing or "
             ">0.5% stale vs the preview price. Either style runs SELLS FIRST and sends "
             "buys only after sell fills confirm, so realised sell proceeds (including "
             "profit on the trador holdings sold) fund the buys; if sells don't fill, "
             "buys are not sent. Market: fire-and-forget at prevailing prices "
             "(rejected when no LTP).",
    )
    confirm = st.checkbox(
        "I confirm this dashboard runs on my Kotak-whitelisted static-IP host, "
        "the preview above is correct, and I want to place these orders now."
    )
    _btn_label = "🚀 Place limit orders at touch" if order_type_choice.startswith("Limit") else "🚀 Place market orders"
    if st.button(_btn_label, disabled=not confirm, width="stretch", type="primary"):
        import time as _time
        # Kotak treats ig/tag as a client order id: reusing "trador" within
        # a session is rejected (stCode 32, verified live) -- unique per order.
        def _uniq_tag(r):
            return f"trador-{r.symbol.lower()}-{r.side.lower()[0]}-{_time.time_ns()}"
        _reqs = [OrderRequest(symbol=r.symbol, side=r.side, qty=int(r.qty), tag=_uniq_tag(r))
                 for r in orders.itertuples()]
        # Two-phase execution: sells first, wait for fills (proceeds incl.
        # profit on trador holdings sold credit in broker margin), then buys.
        # Buys are NOT sent if sells don't fully fill (see adapter).
        with st.spinner("Placing sells first; buys follow only after sell fills confirm..."):
            _ref = {r.symbol: float(r.est_price) for r in orders.itertuples() if float(r.est_price) > 0}
            if order_type_choice.startswith("Limit"):
                _exec = client.place_rebalance_orders(
                    _reqs, use_limit_touch=True, reference_prices=_ref)
            else:
                _exec = client.place_rebalance_orders(
                    _reqs, use_limit_touch=False, reference_prices=_ref)
        results = []
        for res in _exec:
            r = res.request
            results.append({"symbol": r.symbol, "side": r.side, "qty": int(r.qty),
                            "price": r.price, "ok": res.ok,
                            "order_id": res.order_id or "", "message": res.message})
            st.write(f"{r.side} {r.symbol} x{int(r.qty)}"
                     f"{(' @ ' + format(r.price, ',.2f')) if r.price else ''}: "
                     f"**{'OK' if res.ok else 'FAILED'}** {res.order_id or ''} {res.message}")
        st.session_state["broker_exec_results"] = results
        st.session_state.pop("current_holdings_broker_cache", None)
        if any("[reauth-required]" in (r["message"] or "") for r in results):
            _force_reauth("Kotak rejected the session during order placement — "
                          "reconnect (fresh TOTP+MPIN) before placing anything else. "
                          "Check the order book for any orders that did go through.")
        st.warning("Each order attempted exactly once; buys were sent only after sells filled. "
                   "Reconcile fills in the Kotak order book — failed/ambiguous orders are NOT "
                   "retried automatically. Limit orders may stay open if the touch moves away. "
                   "Then refresh holdings.")


@st.dialog("Place orders — Wealthsimple", width="large", on_dismiss=_clear_kotak_dialog_flag)
def _wealthsimple_orders_dialog(target, asof_date, n_stocks, capital, rank_info=None):
    """Connect-to-Wealthsimple + preview + execute flow (Canada universes).

    Mirror of the Kotak Neo dialog for TSX/CADR trading: credentials are
    asked HERE (email + password + TOTP secret seed), remembered on this
    host (0600, gitignored) with the OAuth session, preview auto-builds vs
    LIVE Wealthsimple holdings (sized on trador holdings value only --
    cash ignored, do-not-trade tags shared with the Kotak store), and
    execution is two-phase (sells first, buys only after fills, gated to
    realised proceeds). Wealthsimple has no official public API -- this
    uses its unofficial web API via brokers/wealthsimple.py; local only.
    """
    from brokers.wealthsimple import (
        DEFAULT_CLIENT_ID as _WS_DEFAULT_CLIENT_ID,
        WealthsimpleSessionExpiredError,
        clear_session_cache as _ws_clear_session,
        load_creds_cache as _ws_load_creds,
        load_session_cache as _ws_load_session,
        save_creds_cache as _ws_save_creds,
    )

    st.session_state["kotak_dialog_rerun_token"] = False

    def _ws_rerun() -> None:
        st.session_state["show_kotak_dialog"] = True
        st.session_state["kotak_dialog_rerun_token"] = True
        st.rerun()

    def _force_reauth_ws(message: str) -> None:
        _c = st.session_state.pop("ws_client", None)
        try:
            if _c is not None:
                _c.session = None
        except Exception:
            pass
        _ws_clear_session()
        st.session_state.pop("ws_preview", None)
        st.session_state["ws_auth_error"] = message
        _ws_rerun()

    _ccy_ws = currency_for_universe(universe_label)
    st.caption(
        "Target = current holdings above (after the last completed rebalance). "
        "Wealthsimple access uses its unofficial web API (no public developer API) -- "
        "local host only. Entered credentials/tokens are saved on this host "
        "(gitignored, 0600) and restored on reopen; re-authentication is only "
        "required when Wealthsimple rejects the session. Orders are sized on "
        "trador holdings value only (cash ignored), sells first, buys only "
        "after sell fills."
    )

    client = st.session_state.get("ws_client")
    if client is None:
        _disk_creds = _ws_load_creds()
        _saved = {**_disk_creds, **(st.session_state.get("ws_creds") or {})}

        def _prefill_ws(env_key, default=""):
            import os as _os
            return str(_saved.get(env_key) or _os.environ.get(env_key) or default)

        _restored_session = _ws_load_session(
            _prefill_ws("WS_EMAIL"), _prefill_ws("WS_CLIENT_ID", _WS_DEFAULT_CLIENT_ID))
        if _restored_session:
            try:
                _restored = get_broker(
                    "wealthsimple",
                    email=_prefill_ws("WS_EMAIL"), password=_prefill_ws("WS_PASSWORD"),
                    totp_seed=_prefill_ws("WS_TOTP_SEED"),
                    client_id=_prefill_ws("WS_CLIENT_ID", _WS_DEFAULT_CLIENT_ID),
                    account_id=_prefill_ws("WS_ACCOUNT_ID"),
                    session=_restored_session,
                )
                _restored.connect()
                _restored.get_accounts()  # validation call
                st.session_state["ws_client"] = _restored
                st.session_state["ws_creds"] = _saved
                _ws_rerun()
            except WealthsimpleSessionExpiredError as _exp:
                _ws_clear_session()
                st.session_state["ws_auth_error"] = (
                    f"Saved session was rejected — please re-authenticate. {_exp}")
            except Exception:
                st.caption("Could not validate the saved session just now — reconnect below if needed.")
        client = st.session_state.get("ws_client")
    if client is None:
        if st.session_state.get("ws_auth_error"):
            st.error(st.session_state.pop("ws_auth_error"))
            st.caption("Your entered details have been restored below — fix what's needed and Connect again (re-auth).")
        # A stale 6-digit code saved in the seed field (entered before the
        # dedicated code field existed) is not a seed -- don't prefill it.
        _seed_prefill = _prefill_ws("WS_TOTP_SEED")
        if _seed_prefill.isdigit() and len(_seed_prefill) == 6:
            _seed_prefill = ""
        with st.form("ws_connect_form"):
            email = st.text_input("Wealthsimple email", value=_prefill_ws("WS_EMAIL"))
            password = st.text_input("Password", value=_prefill_ws("WS_PASSWORD"), type="password")
            totp_seed = st.text_input(
                "TOTP secret seed (if 2FA enabled)", value=_seed_prefill, type="password",
                help="The Authenticator SETUP key (not the rotating 6-digit code). Leave blank if you "
                     "don't have the seed -- use the 6-digit code field below instead, or approve "
                     "the sign-in prompt in the Wealthsimple app when connecting.")
            otp_code = st.text_input(
                "2FA code now (6-digit, no seed saved)", value="", type="password",
                help="Only needed when you don't have the TOTP secret seed: open your Authenticator "
                     "app, paste the CURRENT 6-digit code, and Connect immediately (it expires in "
                     "~30s). Used for this login only and never saved -- the refresh token then "
                     "keeps you signed in like Kotak. For hands-free future logins, reset the "
                     "authenticator in Wealthsimple Settings > Security to reveal a new secret "
                     "seed and enter it above instead.")
            _r1, _r2 = st.columns(2)
            with _r1:
                _ws_client_id = st.text_input(
                    "Client ID (advanced)", value=_prefill_ws("WS_CLIENT_ID", _WS_DEFAULT_CLIENT_ID),
                    help="Defaults to the Wealthsimple Trade web client id.")
            with _r2:
                _ws_account_id = st.text_input(
                    "Account ID (optional)", value=_prefill_ws("WS_ACCOUNT_ID"),
                    help="Blank = auto-select the first open CAD account. Find IDs on the account selector after connecting.")
            submitted = st.form_submit_button("Connect to Wealthsimple", width="stretch")
        if submitted:
            _entered = {
                "WS_EMAIL": email.strip(), "WS_PASSWORD": password,
                "WS_TOTP_SEED": totp_seed.strip(),
                "WS_CLIENT_ID": _ws_client_id.strip() or _WS_DEFAULT_CLIENT_ID,
                "WS_ACCOUNT_ID": _ws_account_id.strip(),
            }
            st.session_state["ws_creds"] = _entered
            _ws_save_creds(_entered)
            try:
                client = get_broker(
                    "wealthsimple", email=email.strip(), password=password,
                    totp_seed=totp_seed.strip(),
                    client_id=_entered["WS_CLIENT_ID"],
                    account_id=_entered["WS_ACCOUNT_ID"] or None,
                    otp_code=otp_code.strip() or None)
                with st.spinner("Logging in to Wealthsimple — if prompted, approve the sign-in "
                                "in the Wealthsimple mobile app (may take up to ~2 min)..."):
                    client.connect()
                client.get_accounts()
                client._resolve_account_id()
                st.session_state["ws_client"] = client
                st.session_state.pop("ws_preview", None)
                st.success("Connected to Wealthsimple.")
                _ws_rerun()
            except Exception as e:
                st.session_state["ws_auth_error"] = f"Connect failed: {e}"
                _ws_rerun()
        return

    # Connected: account selector, then auto-preview vs live holdings.
    st.success("Connected to Wealthsimple.")
    try:
        _accounts = client.get_accounts()
    except WealthsimpleSessionExpiredError as e:
        _force_reauth_ws(f"Session expired/rejected — please reconnect. {e}")
        return
    if _accounts:
        _acc_labels = {
            f"{a.get('nickname') or a.get('account_type')} · {a.get('base_currency') or ''} · …{str(a.get('id'))[-6:]}": str(a.get("id"))
            for a in _accounts}
        _cur_label = next((k for k, v in _acc_labels.items() if v == str(client._resolve_account_id())), list(_acc_labels)[0])
        _picked = st.selectbox("Wealthsimple account", list(_acc_labels), index=list(_acc_labels).index(_cur_label))
        if _acc_labels[_picked] != str(client._resolve_account_id()):
            client.account_id = _acc_labels[_picked]
            _merged = {**(st.session_state.get("ws_creds") or {}), "WS_ACCOUNT_ID": client.account_id}
            st.session_state["ws_creds"] = _merged
            _ws_save_creds(_merged)
            st.session_state.pop("ws_preview", None)
            _ws_rerun()
    if st.button("Disconnect / logout", width="stretch"):
        try:
            client.logout()
        except Exception:
            pass
        st.session_state.pop("ws_client", None)
        st.session_state.pop("ws_preview", None)
        _ws_rerun()
        return

    _preview_key = (tuple(target), str(asof_date), universe_label, str(client._resolve_account_id()))
    _cached_preview = st.session_state.get("ws_preview")
    if _cached_preview is None or _cached_preview.get("key") != _preview_key:
        with st.spinner("Building preview vs your live Wealthsimple holdings..."):
            try:
                _holdings = client.get_holdings()
                _excluded = {s for s, h in _holdings.items() if getattr(h, "do_not_trade", False)}
                current = {s: h.qty for s, h in _holdings.items() if s not in _excluded}
                all_syms = sorted(set(target) | set(current))
                live_q = client.get_quotes(all_syms)
                close_wide = load_wide_daily_field("Close", stocks_dir_for_universe(universe_label))
                last_c = close_wide.ffill().iloc[-1].dropna().to_dict()
                prices = {}
                for s in all_syms:
                    p = live_q.get(s) or last_c.get(s)
                    if not p:
                        h = _holdings.get(s)
                        p = h.close_price if h is not None else None
                    if p:
                        prices[s] = float(p)
                _holdings_value = sum(prices[s] * q for s, q in current.items() if s in prices)
                _unrealised_pnl = sum(
                    (prices[s] - float(_holdings[s].avg_price)) * q
                    for s, q in current.items()
                    if s in prices and _holdings.get(s) is not None and _holdings[s].avg_price)
                if _holdings_value <= 0:
                    st.warning("No priced holdings to size buys from — this preview sizes orders "
                               "from holdings value only and does not use available cash.")
                _built_orders, _unpriced_targets = build_order_list(
                    target, current, prices, float(_holdings_value), return_unpriced=True,
                    excluded_symbols=_excluded)
                if _unpriced_targets:
                    st.warning(f"No reference price for target symbols (excluded from orders): {_unpriced_targets}")
                _unpriced_exits = sorted(s for s in current if s not in target and s not in prices)
                if _unpriced_exits:
                    st.warning(f"Held symbols with no reference price will be fully sold at market "
                               f"(est. value unknown): {_unpriced_exits}")
                st.session_state["ws_preview"] = {
                    "orders": _built_orders, "target": target, "asof": asof_date,
                    "holdings_value": float(_holdings_value),
                    "unrealised_pnl": float(_unrealised_pnl),
                    "excluded": sorted(_excluded),
                    "excluded_holdings": _holdings,
                    "key": _preview_key,
                }
            except WealthsimpleSessionExpiredError as e:
                _force_reauth_ws(f"Session expired/rejected — please reconnect. {e}")
            except Exception as e:
                st.error(f"Preview failed: {e}")
                if st.button("Retry preview", width="stretch", type="primary"):
                    st.session_state.pop("ws_preview", None)
                    _ws_rerun()
                return

    preview = st.session_state.get("ws_preview")
    if preview is None:
        st.caption("Building preview vs your live Wealthsimple holdings...")
        return
    # --- ONE table: live holdings -> target -> exact orders to queue ----------
    _all_holdings = preview.get("excluded_holdings") or {}
    _tagged = set(preview.get("excluded") or [])
    orders = preview["orders"]
    buy_v = float(orders.loc[orders["side"] == "BUY", "est_value"].sum()) if len(orders) else 0.0
    sell_v = float(orders.loc[orders["side"] == "SELL", "est_value"].sum()) if len(orders) else 0.0
    _net = buy_v - sell_v
    _holdings_value = float(preview.get("holdings_value") or 0.0)
    _unrealised_pnl = float(preview.get("unrealised_pnl") or 0.0)
    st.divider()
    st.markdown("**Current holdings → target portfolio — orders ready to queue**")
    st.caption("Tick “Do not trade” on any row to exclude it from the diff and all future "
               "previews. Target qty comes from the same sizing that produced the orders.")
    _view = holdings_to_orders_view(
        _all_holdings, _tagged, preview["target"], orders, rank_info or {}, _ccy_ws)
    if len(_view):
        _new_tags = render_holdings_orders_table(_view, "ws_holdings_orders_editor")
        if _new_tags != _tagged:
            from brokers.do_not_trade import save_do_not_trade
            save_do_not_trade(_new_tags)
            st.session_state.pop("ws_preview", None)
            st.info("Tags saved — rebuilding preview...")
            _ws_rerun()
    else:
        st.caption("No holdings or target symbols to show.")
    _missing_tags = sorted(_tagged - set(_all_holdings) - set(preview["target"]))
    if _missing_tags:
        st.caption(f"Do-not-trade (not held / not in target): {', '.join(_missing_tags)}")
    _m1, _m2, _m3, _m4 = st.columns(4)
    _m1.metric("Holdings base", f"{_ccy_ws} {_holdings_value:,.0f}")
    _m2.metric("Sell proceeds", f"{_ccy_ws} {sell_v:,.0f}")
    _m3.metric("Buy cost", f"{_ccy_ws} {buy_v:,.0f}")
    _m4.metric("Net after trades", f"{_ccy_ws} {_net:,.0f}")
    st.caption(f"Unrealised P&L in the base: {_ccy_ws} {_unrealised_pnl:,.0f} · "
               f"target as of {preview['asof'].date()} · cash ignored.")
    if _net > 0:
        st.caption(f"Buys exceed sell proceeds by {_ccy_ws} {_net:,.0f} vs the holdings base "
                   "(e.g. unpriced exits sold at market, or price moves) — execution does not use cash to cover it.")
    if len(orders):
        st.download_button("Download order list (CSV)",
                           orders.to_csv(index=False).encode("utf-8"),
                           file_name=f"order_list_{preview['asof'].date()}.csv", mime="text/csv")
    else:
        st.success("Portfolio already matches the target — no orders needed.")
        return
    order_type_choice = st.radio(
        "Execution style",
        ["Limit at touch (recommended)", "Market"],
        index=0, horizontal=True,
        help="Limit at touch: each order is priced from a FRESH quote fetched immediately "
             "before sending (buys at best ask, sells at best bid, 0.01 tick), one by "
             "one, stopping the batch if a quote is missing or >0.5% stale vs the preview "
             "price. Either style runs SELLS FIRST and sends buys only after sell fills "
             "confirm, gated to realised sale proceeds; if sells don't fill, buys are not sent.",
    )
    confirm = st.checkbox(
        "I confirm this preview is correct and I want to place these orders now."
    )
    _btn_label = "🚀 Place limit orders at touch" if order_type_choice.startswith("Limit") else "🚀 Place market orders"
    if st.button(_btn_label, disabled=not confirm, width="stretch", type="primary"):
        import time as _time
        def _uniq_tag_ws(r):
            return f"trador-{r.symbol.lower()}-{r.side.lower()[0]}-{_time.time_ns()}"
        _reqs = [OrderRequest(symbol=r.symbol, side=r.side, qty=int(r.qty), tag=_uniq_tag_ws(r))
                 for r in orders.itertuples()]
        with st.spinner("Placing sells first; buys follow only after sell fills confirm..."):
            _ref = {r.symbol: float(r.est_price) for r in orders.itertuples() if float(r.est_price) > 0}
            if order_type_choice.startswith("Limit"):
                _exec = client.place_rebalance_orders(
                    _reqs, use_limit_touch=True, reference_prices=_ref)
            else:
                _exec = client.place_rebalance_orders(
                    _reqs, use_limit_touch=False, reference_prices=_ref)
        results = []
        for res in _exec:
            r = res.request
            results.append({"symbol": r.symbol, "side": r.side, "qty": int(r.qty),
                            "price": r.price, "ok": res.ok,
                            "order_id": res.order_id or "", "message": res.message})
            st.write(f"{r.side} {r.symbol} x{int(r.qty)}"
                     f"{(' @ ' + format(r.price, ',.2f')) if r.price else ''}: "
                     f"**{'OK' if res.ok else 'FAILED'}** {res.order_id or ''} {res.message}")
        st.session_state["broker_exec_results"] = results
        st.session_state.pop("current_holdings_broker_cache", None)
        if any("[reauth-required]" in (r["message"] or "") for r in results):
            _force_reauth_ws("Wealthsimple rejected the session during order placement — "
                             "reconnect before placing anything else. "
                             "Check the order book for any orders that did go through.")
        st.warning("Each order attempted exactly once; buys were sent only after sells filled. "
                   "Reconcile fills in Wealthsimple — failed/ambiguous orders are NOT retried "
                   "automatically. Limit orders may stay open if the touch moves away.")


@st.dialog("Place orders — SnapTrade (Wealthsimple)", width="large", on_dismiss=_clear_kotak_dialog_flag)
def _snaptrade_orders_dialog(target, asof_date, n_stocks, capital, rank_info=None):
    """Connect Wealthsimple via SnapTrade + preview + execute (Canada).

    Two auth modes: Personal API Key (your own SnapTrade clientId +
    consumerKey; connect Wealthsimple in the SnapTrade dashboard/portal)
    or Commercial API Key (partner keys + a registered SnapTrade user,
    connected via the Connection Portal link below). Credentials persist
    locally (0600, gitignored). Preview/execution mirror the Kotak and
    Wealthsimple dialogs: holdings-valued sizing (cash ignored), shared
    do-not-trade tags, sells-first fills-gated buys, trador- tags.
    """
    from brokers.snaptrade import (
        DASHBOARD_URL as _SNAP_DASHBOARD_URL,
        SnapTradeSessionExpiredError,
        load_creds_cache as _snap_load_creds,
        save_creds_cache as _snap_save_creds,
    )

    st.session_state["kotak_dialog_rerun_token"] = False

    def _snap_rerun() -> None:
        st.session_state["show_kotak_dialog"] = True
        st.session_state["kotak_dialog_rerun_token"] = True
        st.rerun()

    def _force_reauth_snap(message: str) -> None:
        st.session_state.pop("snap_client", None)
        st.session_state.pop("snap_preview", None)
        st.session_state["snap_auth_error"] = message
        _snap_rerun()

    _ccy_st = currency_for_universe(universe_label)
    st.caption(
        "Wealthsimple holdings/orders via SnapTrade (supported partner API). "
        "Personal mode: create a free SnapTrade account, connect Wealthsimple "
        "in its dashboard, then paste your Personal Client ID + Consumer Key here. "
        "Commercial mode: partner keys + register a SnapTrade user below, then "
        "connect Wealthsimple through the Connection Portal link. Credentials are "
        "saved only on this host (0600, gitignored)."
    )

    client = st.session_state.get("snap_client")
    if client is None:
        if st.session_state.get("snap_auth_error"):
            st.error(st.session_state.pop("snap_auth_error"))
        _disk = {**_snap_load_creds(), **(st.session_state.get("snap_creds") or {})}

        def _pf_snap(k, default=""):
            return str(_disk.get(k) or default)

        _mode_default = "Commercial API Key" if _pf_snap("ST_MODE").lower() == "commercial" else "Personal API Key"
        st.session_state.setdefault("snap_mode_input", _mode_default)
        _mode_label = st.selectbox("SnapTrade auth mode", ["Personal API Key", "Commercial API Key"],
                                   key="snap_mode_input")
        _is_commercial = _mode_label.startswith("Commercial")
        _cid = st.text_input("Client ID", value=_pf_snap("ST_CLIENT_ID"), key="snap_client_id_input")
        _ckey = st.text_input("Consumer Key", value=_pf_snap("ST_CONSUMER_KEY"), type="password",
                              key="snap_consumer_key_input")
        _uid = _usecret = None
        if _is_commercial:
            _uid = st.text_input("SnapTrade User ID", value=_pf_snap("ST_USER_ID", "trador-canada"),
                                 key="snap_user_id_input",
                                 help="A permanent ID you choose (not your email). Register it once below.")
            _usecret = st.text_input("User Secret", value=_pf_snap("ST_USER_SECRET"), type="password",
                                     key="snap_user_secret_input",
                                     help="Generated by Register (below) and saved locally.")
        _acct = st.text_input("Account ID (optional)", value=_pf_snap("ST_ACCOUNT_ID"),
                              key="snap_account_id_input",
                              help="Blank = auto-select the Wealthsimple account after connecting.")

        def _collect_creds() -> dict:
            return {"ST_MODE": "commercial" if _is_commercial else "personal",
                    "ST_CLIENT_ID": _cid.strip(), "ST_CONSUMER_KEY": _ckey,
                    "ST_USER_ID": (_uid or "").strip(), "ST_USER_SECRET": (_usecret or ""),
                    "ST_ACCOUNT_ID": _acct.strip()}

        def _make_client(creds: dict, secret_override=None):
            return get_broker(
                "snaptrade", client_id=creds["ST_CLIENT_ID"], consumer_key=creds["ST_CONSUMER_KEY"],
                user_id=creds["ST_USER_ID"] or None,
                user_secret=secret_override if secret_override is not None else (creds["ST_USER_SECRET"] or None),
                account_id=creds["ST_ACCOUNT_ID"] or None, mode=creds["ST_MODE"])

        _b1, _b2, _b3 = st.columns(3)
        with _b1:
            if st.button("Save & Test connection", width="stretch"):
                _creds = _collect_creds()
                st.session_state["snap_creds"] = _creds
                _snap_save_creds(_creds)
                try:
                    _c = _make_client(_creds)
                    _c.connect()
                    st.session_state["snap_client"] = _c
                    st.session_state.pop("snap_preview", None)
                    if not _c.get_accounts():
                        st.session_state["snap_auth_error"] = (
                            "Connected to SnapTrade, but no brokerage account is linked yet — "
                            "connect Wealthsimple via the portal/dashboard below, then Refresh accounts.")
                    _snap_rerun()
                except Exception as e:
                    st.session_state["snap_auth_error"] = f"Connect failed: {e}"
                    _snap_rerun()
        with _b2:
            if _is_commercial and st.button("Register SnapTrade user", width="stretch"):
                _creds = _collect_creds()
                _snap_save_creds(_creds)
                try:
                    _c = _make_client(_creds, secret_override="")
                    _secret = _c.register_user(_creds["ST_USER_ID"] or "trador-canada")
                    st.session_state["snap_user_secret_input"] = _secret
                    st.session_state["snap_creds"] = {**_creds, "ST_USER_SECRET": _secret,
                                                      "ST_USER_ID": _c.user_id}
                    st.success("SnapTrade user registered — secret saved. Now open the Connection Portal and connect Wealthsimple.")
                except Exception as e:
                    st.error(f"Register failed: {e}")
        with _b3:
            if st.button("Connect Wealthsimple (portal)", width="stretch"):
                if _is_commercial:
                    _creds = _collect_creds()
                    try:
                        _c = _make_client(_creds)
                        _url = _c.login_portal_url()
                        st.link_button("Open SnapTrade Connection Portal (5 min)", _url, width="stretch")
                        st.caption("Connect your Wealthsimple account there, then use Save & Test / Refresh accounts here.")
                    except Exception as e:
                        st.error(f"Portal link failed: {e}")
                else:
                    st.link_button("Open SnapTrade Dashboard", _SNAP_DASHBOARD_URL, width="stretch")
                    st.caption("Connect Wealthsimple in the dashboard (Connections), then Save & Test here.")
        if client is None:
            return

    # Connected: account selector, then auto-preview vs live holdings.
    st.success("Connected to SnapTrade (Wealthsimple).")
    try:
        _accounts = client.get_accounts()
    except SnapTradeSessionExpiredError as e:
        _force_reauth_snap(f"SnapTrade auth rejected — check credentials. {e}")
        return
    except Exception as e:
        _accounts = []
        st.warning(f"Could not list accounts: {e}")
    if _accounts:
        _acc_labels: dict[str, str] = {}
        for _a in _accounts:
            _lab = client.account_label(_a)
            _base_l, _n_l = _lab, 2
            while _lab in _acc_labels:
                _lab = f"{_base_l} ({_n_l})"
                _n_l += 1
            _acc_labels[_lab] = str(_a.get("id"))
        _cur_label = next((k for k, v in _acc_labels.items() if v == str(client._resolve_account_id())),
                          list(_acc_labels)[0])
        _picked = st.selectbox("SnapTrade account", list(_acc_labels),
                               index=list(_acc_labels).index(_cur_label))
        if _acc_labels[_picked] != str(client._resolve_account_id()):
            client.account_id = _acc_labels[_picked]
            _merged = {**_snap_load_creds(), **(st.session_state.get("snap_creds") or {}),
                       "ST_ACCOUNT_ID": client.account_id}
            st.session_state["snap_creds"] = _merged
            _snap_save_creds(_merged)
            client._accounts_cache = None
            st.session_state.pop("snap_preview", None)
            _snap_rerun()
    else:
        st.info("No brokerage account linked yet. Connect Wealthsimple via SnapTrade Portal/dashboard above, "
                "then click below.")
        if st.button("🔄 Refresh accounts", width="stretch"):
            client._accounts_cache = None
            _snap_rerun()
        if st.button("Disconnect", width="stretch"):
            st.session_state.pop("snap_client", None)
            _snap_rerun()
        return
    if st.button("Disconnect", width="stretch"):
        try:
            client.logout()
        except Exception:
            pass
        st.session_state.pop("snap_client", None)
        st.session_state.pop("snap_preview", None)
        _snap_rerun()
        return

    _preview_key = (tuple(target), str(asof_date), universe_label, str(client._resolve_account_id()))
    _cached_preview = st.session_state.get("snap_preview")
    if _cached_preview is None or _cached_preview.get("key") != _preview_key:
        with st.spinner("Building preview vs your live Wealthsimple holdings (via SnapTrade)..."):
            try:
                _holdings = client.get_holdings()
                _excluded = {s for s, h in _holdings.items() if getattr(h, "do_not_trade", False)}
                # Exact units (incl. fractional) for the holdings VALUE /
                # P&L sizing base; build_order_list int-truncates held qty
                # for the whole-share order diffs themselves.
                current = {s: (h.units if getattr(h, "units", None) is not None else h.qty)
                           for s, h in _holdings.items() if s not in _excluded}
                _all_units = {s: (h.units if getattr(h, "units", None) is not None else h.qty)
                              for s, h in _holdings.items()}
                all_syms = sorted(set(target) | set(_all_units))
                live_q = client.get_quotes(all_syms)
                close_wide = load_wide_daily_field("Close", stocks_dir_for_universe(universe_label))
                last_c = close_wide.ffill().iloc[-1].dropna().to_dict()
                prices = {}
                for s in all_syms:
                    p = live_q.get(s) or last_c.get(s)
                    if not p:
                        h = _holdings.get(s)
                        p = h.close_price if h is not None else None
                    if p:
                        prices[s] = float(p)
                # Sizing base = TOTAL value of all broker holdings (exact
                # units x preview prices, incl. do-not-trade names) -- the
                # same total Current holdings shows. Do-not-trade names
                # are still excluded from the order diffs themselves;
                # their value counts in the base the slices are cut from.
                _total_holdings_value = sum(
                    prices[s] * q for s, q in _all_units.items() if s in prices)
                _tradeable_value = sum(prices[s] * q for s, q in current.items() if s in prices)
                _holdings_value = _total_holdings_value if _total_holdings_value > 0 else _tradeable_value
                # Wealthsimple only: the sizing base also includes the
                # account's CAD cash (total account value = holdings +
                # cash). Kotak/Nifty sizing stays holdings-only.
                try:
                    _cash = float(client.get_cash_balance())
                except SnapTradeSessionExpiredError:
                    raise
                except Exception:
                    _cash = 0.0
                if _cash < 0:
                    _cash = 0.0
                _holdings_value += _cash
                _unrealised_pnl = sum(
                    (prices[s] - float(_holdings[s].avg_price)) * q
                    for s, q in _all_units.items()
                    if s in prices and _holdings.get(s) is not None and _holdings[s].avg_price)
                if _holdings_value <= 0:
                    st.warning("No priced holdings to size buys from — this preview sizes orders "
                               "from holdings value only and does not use available cash.")
                # Wealthsimple supports fractional orders (incl. limit), so
                # size Canada rebalances in exact fractional units.
                _built_orders, _unpriced_targets = build_order_list(
                    target, current, prices, float(_holdings_value), return_unpriced=True,
                    excluded_symbols=_excluded, fractional=True)
                if _unpriced_targets:
                    st.warning(f"No reference price for target symbols (excluded from orders): {_unpriced_targets}")
                _unpriced_exits = sorted(s for s in current if s not in target and s not in prices)
                if _unpriced_exits:
                    st.warning(f"Held symbols with no reference price will be fully sold at market "
                               f"(est. value unknown): {_unpriced_exits}")
                st.session_state["snap_preview"] = {
                    "orders": _built_orders, "target": target, "asof": asof_date,
                    "holdings_value": float(_holdings_value),
                    "cash": float(_cash),
                    "unrealised_pnl": float(_unrealised_pnl),
                    "excluded": sorted(_excluded),
                    "excluded_holdings": _holdings,
                    "key": _preview_key,
                }
            except SnapTradeSessionExpiredError as e:
                _force_reauth_snap(f"SnapTrade auth rejected — check credentials. {e}")
            except Exception as e:
                st.error(f"Preview failed: {e}")
                if st.button("Retry preview", width="stretch", type="primary"):
                    st.session_state.pop("snap_preview", None)
                    _snap_rerun()
                return

    preview = st.session_state.get("snap_preview")
    if preview is None:
        st.caption("Building preview vs your live Wealthsimple holdings (via SnapTrade)...")
        return
    # --- ONE table: live holdings -> target -> exact orders to queue ----------
    _all_holdings = preview.get("excluded_holdings") or {}
    _tagged = set(preview.get("excluded") or [])
    orders = preview["orders"]
    buy_v = float(orders.loc[orders["side"] == "BUY", "est_value"].sum()) if len(orders) else 0.0
    sell_v = float(orders.loc[orders["side"] == "SELL", "est_value"].sum()) if len(orders) else 0.0
    _net = buy_v - sell_v
    _holdings_value = float(preview.get("holdings_value") or 0.0)
    _unrealised_pnl = float(preview.get("unrealised_pnl") or 0.0)
    st.divider()
    st.markdown("**Current holdings → target portfolio — orders ready to queue**")
    st.caption("Tick “Do not trade” on any row to exclude it from the diff and all future "
               "previews. Target qty comes from the same sizing that produced the orders.")
    _view = holdings_to_orders_view(
        _all_holdings, _tagged, preview["target"], orders, rank_info or {}, _ccy_st)
    if len(_view):
        _new_tags = render_holdings_orders_table(_view, "snap_holdings_orders_editor")
        if _new_tags != _tagged:
            from brokers.do_not_trade import save_do_not_trade
            save_do_not_trade(_new_tags)
            st.session_state.pop("snap_preview", None)
            st.info("Tags saved — rebuilding preview...")
            _snap_rerun()
    else:
        st.caption("No holdings or target symbols to show.")
    _missing_tags = sorted(_tagged - set(_all_holdings) - set(preview["target"]))
    if _missing_tags:
        st.caption(f"Do-not-trade (not held / not in target): {', '.join(_missing_tags)}")
    _m1, _m2, _m3, _m4 = st.columns(4)
    _m1.metric("Holdings base", f"{_ccy_st} {_holdings_value:,.0f}")
    _m2.metric("Sell proceeds", f"{_ccy_st} {sell_v:,.0f}")
    _m3.metric("Buy cost", f"{_ccy_st} {buy_v:,.0f}")
    _m4.metric("Net after trades", f"{_ccy_st} {_net:,.0f}")
    st.caption(f"Unrealised P&L in the base: {_ccy_st} {_unrealised_pnl:,.0f} · "
               f"base includes CAD {float(preview.get('cash') or 0.0):,.0f} account cash · "
               f"target as of {preview['asof'].date()}.")
    if _net > 0:
        st.caption(f"Buys exceed sell proceeds by {_ccy_st} {_net:,.0f} vs the holdings base "
                   "(e.g. unpriced exits sold at market, or price moves) — execution covers "
                   "the difference from the account cash above plus realised sell proceeds.")
    if len(orders):
        st.download_button("Download order list (CSV)",
                           orders.to_csv(index=False).encode("utf-8"),
                           file_name=f"order_list_{preview['asof'].date()}.csv", mime="text/csv")
    else:
        st.success("Portfolio already matches the target — no orders needed.")
        return
    order_type_choice = st.radio(
        "Execution style",
        ["Limit at touch (recommended)", "Market"],
        index=0, horizontal=True,
        help="Limit at touch: fresh quote per order (buys at best ask, sells at best bid, "
             "0.01 tick), stale-quote guard stops the batch. Fractional quantities are sent "
             "as market orders at the touch (Wealthsimple does not support fractional limit "
             "orders; fractional buys go by dollar notional amount). Either style runs "
             "SELLS FIRST and sends buys only after sell fills confirm, gated to realised "
             "proceeds.",
    )
    confirm = st.checkbox(
        "I confirm this preview is correct and I want to place these orders now."
    )
    _btn_label = "🚀 Place limit orders at touch" if order_type_choice.startswith("Limit") else "🚀 Place market orders"
    if st.button(_btn_label, disabled=not confirm, width="stretch", type="primary"):
        import time as _time
        def _uniq_tag_snap(r):
            return f"trador-{r.symbol.lower()}-{r.side.lower()[0]}-{_time.time_ns()}"
        _reqs = [OrderRequest(symbol=r.symbol, side=r.side, qty=float(r.qty), tag=_uniq_tag_snap(r))
                 for r in orders.itertuples()]
        with st.spinner("Placing sells first; buys follow only after sell fills confirm..."):
            _ref = {r.symbol: float(r.est_price) for r in orders.itertuples() if float(r.est_price) > 0}
            _start_cash = float(preview.get("cash") or 0.0)
            if order_type_choice.startswith("Limit"):
                _exec = client.place_rebalance_orders(
                    _reqs, use_limit_touch=True, reference_prices=_ref,
                    starting_cash=_start_cash)
            else:
                _exec = client.place_rebalance_orders(
                    _reqs, use_limit_touch=False, reference_prices=_ref,
                    starting_cash=_start_cash)
        def _fmt_qty(q) -> str:
            q = float(q)
            return f"{int(q):,}" if q.is_integer() else f"{q:,.4f}".rstrip("0").rstrip(".")

        results = []
        for res in _exec:
            r = res.request
            results.append({"symbol": r.symbol, "side": r.side, "qty": float(r.qty),
                            "price": r.price, "ok": res.ok,
                            "order_id": res.order_id or "", "message": res.message})
            st.write(f"{r.side} {r.symbol} x{_fmt_qty(r.qty)}"
                     f"{(' @ ' + format(r.price, ',.2f')) if r.price else ''}: "
                     f"**{'OK' if res.ok else 'FAILED'}** {res.order_id or ''} {res.message}")
        st.session_state["broker_exec_results"] = results
        st.session_state.pop("current_holdings_broker_cache", None)
        if any("[reauth-required]" in (r["message"] or "") for r in results):
            _force_reauth_snap("SnapTrade rejected the credentials during order placement — "
                               "check Client ID/Consumer Key (and user secret) before retrying. "
                               "Check the order book for any orders that did go through.")
        st.warning("Each order attempted exactly once; buys were sent only after sells filled. "
                   "Reconcile fills in Wealthsimple (via SnapTrade) — failed/ambiguous orders are "
                   "NOT retried automatically.")


st.caption(
    "Cross-sectional momentum: rank stocks by trailing return, go long the top N "
    "equal-weighted, rebalance periodically."
)

with st.sidebar:
    st.header("Universe")
    universe_options = list(UNIVERSES.keys())
    # Shared selection across pages: sync this page's widget from the shared
    # "universe_select" value (see _universe_for_title above and
    # streamlit_cache.sync_universe_widget), write back on change.
    sync_universe_widget("app_universe", universe_options)
    universe_label = st.selectbox(
        "Universe", universe_options, index=universe_options.index("Nifty 500"), key="app_universe",
        on_change=_save_universe_choice, args=("app_universe",),
        help="Restricts stock selection to one index's CURRENT constituents (a snapshot, "
             "not point-in-time -- NSE doesn't publish historical inclusion/exclusion logs for "
             "these indices the way it does for the Nifty 500, and no equivalent free calendar "
             "is used here for the US indices). Nifty 500 uses the point-in-time membership "
             "calendar below instead when that toggle is on, so picking it here doesn't "
             "restrict anything further. The US entries pair by size with the Indian ones "
             "next to them: S&P 500 with Nifty 500 (broad ~500), NASDAQ-100 with Nifty 100 "
             "(large 100) -- and the benchmark line below switches to match (S&P 500 / "
             "NASDAQ-100 index respectively) when one of them is picked. Canada 500 sits "
             "with the S&P 500 (Canada's broad-market match): it is the S&P/TSX Composite "
             "(~220 names -- Canada has no 500-stock index) plus ~40 TSX-listed CAD-hedged "
             "CDRs on US megacaps (NVDA, AAPL, MSFT, ...; listings from 2022), priced in CAD "
             "and benchmarked to the TSX Composite. US CDRs (CAD Hedged) next to it is the "
             "CDR-only pool (~40 names), benchmarked to XSP (S&P 500 hedged to CAD). "
             "The combined 'Canada + Nifty 500' / 'Canada + Nifty Total Market' universes merge "
             "the TSX Composite with the Nifty 500 (or the wider Nifty Total Market) into one "
             "ranking (top N across both, IN_/CA_-prefixed symbols, prices in native "
             "Rs/CAD -- returns are averaged across markets, FX is not modelled), benchmarked "
             "to a 50/50 TSX/Nifty average; they have no single-broker execution."
    )
    is_us = is_us_universe(universe_label)
    is_ca = is_ca_universe(universe_label)
    is_non_india = is_us or is_ca or is_merged_universe(universe_label)
    stocks_dir = stocks_dir_for_universe(universe_label)
    bench_file = benchmark_file_for_universe(universe_label)
    bench_label = benchmark_label_for_universe(universe_label)
    _ccy = currency_for_universe(universe_label)  # Rs (NSE) / USD (US) / CAD (Canada) for all money labels below
    market_data_ok = True
    if is_non_india:
        _dl_script = ("scripts/download_us_data.py" if is_us else
                      "scripts/download_ca_data.py" if is_ca else
                      "scripts/download_ca_data.py + the Nifty 500 download")
        _dl_zip = "us_stocks.zip" if is_us else "ca_stocks.zip"
        with st.spinner(f"Fetching {stocks_dir.name} price data (first run only)..."):
            market_data_ok = ensure_stock_data_for_universe(universe_label)
        if not market_data_ok:
            st.warning(
                f"Price data (data/{stocks_dir.name}/) isn't available on this deployment yet -- "
                f"run `python {_dl_script}` and upload the resulting "
                f"{_dl_zip} release asset (see README). Showing no results until then."
            )
    allowed_symbols = cached_load_universe_symbols(universe_label) if universe_label != "Nifty 500" else None
    if allowed_symbols is not None:
        st.caption(
            f"Restricted to the current {len(allowed_symbols)} constituents of {universe_label}. "
            + (
                f"Prices are in {currency_for_universe(universe_label)}, from data/{stocks_dir.name}/ -- "
                "a separate dataset from the Indian stocks, loaded only for this universe."
                if is_non_india else
                "Point-in-time membership below applies to the Nifty 500 universe only; this "
                "universe uses its current-constituents snapshot across all history."
            )
        )

    st.header("Strategy parameters")
    sync_universe_filter_widget("app_n_stocks", "n_stocks", universe_label, 10)
    n_stocks = st.slider("Number of stocks held", min_value=5, max_value=100, value=10, step=5,
                         key="app_n_stocks", on_change=_save_universe_filter_choice,
                         args=("app_n_stocks", "n_stocks", universe_label))

    sync_freq_widget("app_rebal_freq", ["Monthly", "Weekly"], universe_label)
    rebal_freq_label = st.radio(
        "Rebalancing frequency", ["Monthly", "Weekly"], index=0, key="app_rebal_freq",
        on_change=_save_freq_choice, args=("app_rebal_freq", universe_label),
        help="Weekly re-derives the entire strategy (price series, ranking lookback/skip, "
             "rebalancing) on a weekly grid instead of monthly -- not just a faster rebalance "
             "of the same monthly ranking. The GOLDBEES regime filter isn't available in weekly "
             "mode yet (its lookback windows are calibrated in months)."
    )
    is_weekly = rebal_freq_label == "Weekly"
    period_word = "week" if is_weekly else "month"
    price_freq = "W-FRI" if is_weekly else "ME"

    if is_weekly:
        sync_universe_filter_widget("app_hold_weeks", "hold_weeks", universe_label, 1)
        hold_months = st.slider("Rebalancing period (weeks)", min_value=1, max_value=6, value=1, step=1,
                                key="app_hold_weeks", on_change=_save_universe_filter_choice,
                                args=("app_hold_weeks", "hold_weeks", universe_label))
        sync_universe_filter_widget("app_lookback_weeks", "lookback_weeks", universe_label, 48)
        lookback_months = st.slider(
            "Trailing return lookback (weeks)", min_value=4, max_value=104, value=48, step=1,
            key="app_lookback_weeks", on_change=_save_universe_filter_choice,
            args=("app_lookback_weeks", "lookback_weeks", universe_label),
            help="48 weeks is roughly an 11-month lookback expressed in weeks (the monthly mode's default lookback is 10 months)."
        )
        sync_universe_filter_widget("app_skip_weeks", "skip_weeks", universe_label, 4)
        skip_months = st.slider(
            "Skip period (weeks)", min_value=0, max_value=12, value=4, step=1,
            key="app_skip_weeks", on_change=_save_universe_filter_choice,
            args=("app_skip_weeks", "skip_weeks", universe_label),
            help="Excludes the most recent N weeks from the lookback, to avoid short-term reversal effects."
        )
    else:
        sync_universe_filter_widget("app_hold_months", "hold_months", universe_label, 1)
        hold_months = st.slider("Rebalancing period (months)", min_value=1, max_value=12, value=1, step=1,
                                key="app_hold_months", on_change=_save_universe_filter_choice,
                                args=("app_hold_months", "hold_months", universe_label))
        sync_universe_filter_widget("app_lookback_months", "lookback_months", universe_label, 10)
        lookback_months = st.slider(
            "Trailing return lookback (months)", min_value=1, max_value=24, value=10, step=1,
            key="app_lookback_months", on_change=_save_universe_filter_choice,
            args=("app_lookback_months", "lookback_months", universe_label),
        )
        sync_universe_filter_widget("app_skip_months", "skip_months", universe_label, 1)
        skip_months = st.slider(
            "Skip period (months)", min_value=0, max_value=3, value=1, step=1,
            key="app_skip_months", on_change=_save_universe_filter_choice,
            args=("app_skip_months", "skip_months", universe_label),
            help="Excludes the most recent N months from the lookback, to avoid short-term reversal effects."
        )

    sync_universe_filter_widget("app_weighting", "weighting", universe_label,
                                f"Equal weight every {period_word}")
    # Stored label may name the OTHER frequency's first option (e.g. saved
    # monthly "Equal weight every month" while now weekly) -- reset to the
    # current default rather than letting Streamlit reject the value.
    if st.session_state.get("app_weighting") not in (
            f"Equal weight every {period_word}", "Equal weight at rebalance, drift between"):
        st.session_state["app_weighting"] = f"Equal weight every {period_word}"
    weighting_label = st.radio(
        "Rebalancing weight method",
        [f"Equal weight every {period_word}", "Equal weight at rebalance, drift between"],
        index=0, key="app_weighting", on_change=_save_universe_filter_choice,
        args=("app_weighting", "weighting", universe_label),
        help=f"Equal weight every {period_word}: weights reset to exactly 1/N every {period_word}, "
             "even between rebalances -- a winner's gain never lets it grow as a share of the "
             f"portfolio for next {period_word}. Equal weight at rebalance, drift between: weights "
             "are set to 1/N only at each rebalance; between rebalances a stock's own performance "
             "lets its weight drift up or down (winners compound, laggards shrink) until the next "
             "rebalance resets everyone -- this is how real equal-weight index funds/ETFs actually work."
    )
    weighting_mode = "equal_monthly" if weighting_label.startswith("Equal weight every") else "drift"

    sync_universe_filter_widget("app_stoploss", "stoploss", universe_label, False)
    use_stoploss = st.checkbox(
        "Per-stock stoploss", value=False, key="app_stoploss",
        on_change=_save_universe_filter_choice, args=("app_stoploss", "stoploss", universe_label),
        help="Optional daily-level risk control, independent of the rebalancing period. Each "
             "stock is bought at its rebalance-day close; on any later trading day its close "
             "falls to stoploss% below where it was bought, it's sold that same close and the "
             "slot holds cash. New stocks are only ever added at the next scheduled rebalance -- "
             "a stopped-out slot doesn't get replaced with a different stock mid-period. "
             "Requires daily price data (a bit slower to compute) and always uses discrete "
             "per-stock entry/exit tracking, overriding the weighting method above for pricing "
             "purposes while it's on."
    )
    stoploss_pct = 10.0
    max_reentries = 0
    if use_stoploss:
        sync_universe_filter_widget("app_stoploss_pct", "stoploss_pct", universe_label, 10.0)
        stoploss_pct = st.slider(
            "Stoploss (% below buy price)", min_value=1.0, max_value=50.0, value=10.0, step=1.0,
            key="app_stoploss_pct", on_change=_save_universe_filter_choice,
            args=("app_stoploss_pct", "stoploss_pct", universe_label),
        )
        sync_universe_filter_widget("app_reentries", "max_reentries", universe_label, 0)
        max_reentries = st.slider(
            "Number of re-entries allowed", min_value=0, max_value=5, value=0, step=1,
            key="app_reentries", on_change=_save_universe_filter_choice,
            args=("app_reentries", "max_reentries", universe_label),
            help="0 = once stopped out, the slot stays in cash for the rest of the holding "
                 "period. N > 0: after a stop, if the SAME stock's close later rises back above "
                 "its original buy price for this holding period, it's bought again at the "
                 "next day's open (a fresh stoploss is set from that new price) -- up to N "
                 "times per holding period."
        )

    sync_universe_filter_widget("app_exec_lag", "exec_lag", universe_label, True)
    use_execution_lag = st.checkbox(
        f"T+1 execution (signal at {period_word}-end close, trade at next open ~9:15 AM)", value=True,
        key="app_exec_lag", on_change=_save_universe_filter_choice,
        args=("app_exec_lag", "exec_lag", universe_label),
        help=f"Realistic execution timing, ON by default: the rebalance ranking is still "
             f"computed from the {period_word}-end close (unchanged), but entries and exits are "
             "executed on the NEXT trading day's open -- NSE's market open, ~9:15 AM (this "
             "backtest uses daily bars, not intraday, so Open is the stand-in for a 9:15 AM "
             "fill). A stock being dropped is held (and keeps accruing return) "
             "through that next day's open, where it's sold; a stock being added is bought at "
             "that open, so it only starts accruing return from there. Stocks that stay held "
             "across a rebalance are unaffected. Requires daily price data (a bit slower to "
             "compute). Turn off to instead fill everything at the same close used for ranking."
    )
    if use_stoploss and use_execution_lag:
        st.caption(
            f"Note: stoploss and T+1 execution don't currently compose -- for any {period_word} "
            "where both would apply, T+1 execution's calculation wins (it doesn't account for "
            "stops/re-entries happening intra-period)."
        )

    sync_universe_filter_widget("app_exit_band", "exit_band", universe_label, False)
    use_exit_band = st.checkbox(
        "Custom exit criteria", value=False, key="app_exit_band",
        on_change=_save_universe_filter_choice, args=("app_exit_band", "exit_band", universe_label),
        help="Optional turnover-reduction rule. Off: a held stock exits as soon as its "
             "momentum rank falls out of the top N (same as entries). On: a held stock "
             "is only exited once its rank falls below N x (1 + exit%) -- new stocks are "
             "still only ever added from the top N."
    )
    exit_band_pct = 0.0
    if use_exit_band:
        sync_universe_filter_widget("app_exit_band_pct", "exit_band_pct", universe_label, 100)
        exit_band_pct = st.slider(
            "Exit threshold (% beyond N)", min_value=0, max_value=300, value=100, step=10,
            key="app_exit_band_pct", on_change=_save_universe_filter_choice,
            args=("app_exit_band_pct", "exit_band_pct", universe_label),
        )
        exit_rank_preview = int(round(n_stocks * (1 + exit_band_pct / 100)))
        st.caption(
            f"With {n_stocks} stocks and {exit_band_pct}% exit criteria, a held stock "
            f"exits once its rank falls below {exit_rank_preview}."
        )

    use_regime_filter = False
    gold_entry_lookback = 150
    gold_exit_lookback = 55
    if is_non_india:
        st.caption(
            "GOLDBEES defensive rotation isn't available for non-Indian universes -- it's an "
            "India-specific rule (INR gold ETF vs the Nifty 500's trailing return), not a "
            "generic US-stock-market regime filter."
        )
    elif is_weekly:
        st.caption(
            "GOLDBEES defensive rotation isn't available in weekly mode yet -- its 150/55 "
            "lookback windows are calibrated in months, and reinterpreting them as weeks would "
            "silently change the regime timing rather than just rebalancing faster. Switch back "
            "to Monthly to use it."
        )
    else:
        sync_universe_filter_widget("app_regime", "regime", universe_label, False)
        use_regime_filter = st.checkbox(
            "GOLDBEES defensive rotation", value=False, key="app_regime",
            on_change=_save_universe_filter_choice, args=("app_regime", "regime", universe_label),
            help="Optional regime filter. At each rebalance: while running the momentum "
                 "portfolio, if GOLDBEES's trailing return beats the Nifty 500's over the "
                 "entry lookback, switch the ENTIRE portfolio to GOLDBEES. While in GOLDBEES, "
                 "switch back to the momentum portfolio once the Nifty 500's trailing return "
                 "beats GOLDBEES's over the (shorter) exit lookback. Uses GOLDBEES (Nippon "
                 "India ETF Gold BeES) as the actual investable gold instrument, not a spot "
                 "gold index."
        )
    if use_regime_filter:
        sync_universe_filter_widget("app_gold_entry", "gold_entry", universe_label, 150)
        gold_entry_lookback = st.number_input(
            "GOLDBEES entry lookback (months)", min_value=1, max_value=200, value=150, step=1,
            key="app_gold_entry", on_change=_save_universe_filter_choice,
            args=("app_gold_entry", "gold_entry", universe_label),
            help="Trailing-return period compared between Nifty 500 and GOLDBEES to decide "
                 "whether to switch INTO GOLDBEES."
        )
        sync_universe_filter_widget("app_gold_exit", "gold_exit", universe_label, 55)
        gold_exit_lookback = st.number_input(
            "GOLDBEES exit lookback (months)", min_value=1, max_value=200, value=55, step=1,
            key="app_gold_exit", on_change=_save_universe_filter_choice,
            args=("app_gold_exit", "gold_exit", universe_label),
            help="Trailing-return period compared between Nifty 500 and GOLDBEES to decide "
                 "whether to switch BACK to the momentum portfolio."
        )
        st.caption(
            "Note: GOLDBEES data starts 2009-01-02, so the entry check (needing "
            f"{gold_entry_lookback} months of gold history) can't produce a signal until "
            "roughly that many months after gold's inception -- expect this filter to be "
            "inactive for the earlier years of the backtest. Also, the cost/tax simulation "
            "below charges the equity-side cost of liquidating/rebuilding the stock "
            "portfolio around a gold rotation, but not the gold ETF leg's own cost or tax."
        )

    st.header("Volatility & risk-adjusted ranking")
    sync_universe_filter_widget("app_ranking_method", "ranking_method", universe_label, "Absolute trailing return (default)")
    ranking_method_label = st.radio(
        "Ranking method", ["Absolute trailing return (default)", "Risk-adjusted (return / volatility)"],
        index=0, key="app_ranking_method", on_change=_save_universe_filter_choice,
        args=("app_ranking_method", "ranking_method", universe_label),
        help="Risk-adjusted divides each stock's trailing return by its own trailing ANNUALIZED "
             "volatility (std dev of the same lookback window's monthly returns x sqrt(12)) -- a "
             "Sharpe-like score, favoring smoother trends over merely bigger ones. Stocks with "
             "zero/undefined volatility are excluded, since the ratio wouldn't be meaningful."
    )
    use_risk_adjusted = ranking_method_label.startswith("Risk-adjusted")
    sync_universe_filter_widget("app_vol_filter", "vol_filter", universe_label, False)
    use_volatility_filter = st.checkbox(
        "Volatility filter", value=False, key="app_vol_filter",
        on_change=_save_universe_filter_choice, args=("app_vol_filter", "vol_filter", universe_label),
        help="Excludes any stock whose trailing annualized volatility (same definition as above) "
             "exceeds the threshold below, before ranking -- independent of the ranking method "
             "chosen above."
    )
    max_volatility_pct = None
    if use_volatility_filter:
        sync_universe_filter_widget("app_vol_pct", "vol_pct", universe_label, 60.0)
        max_volatility_pct = st.slider(
            "Max annualized volatility (%)", min_value=10.0, max_value=200.0, value=60.0, step=5.0,
            key="app_vol_pct", on_change=_save_universe_filter_choice,
            args=("app_vol_pct", "vol_pct", universe_label),
        )

    sync_universe_filter_widget("app_sanity_filter", "sanity_filter", universe_label, True)
    use_return_sanity_filter = st.checkbox(
        "Data sanity filter: exclude implausible trailing returns", value=True, key="app_sanity_filter",
        on_change=_save_universe_filter_choice, args=("app_sanity_filter", "sanity_filter", universe_label),
        help="Excludes a stock from ranking if its RAW trailing return (before any "
             "risk-adjustment) exceeds the threshold below. Added after finding 110 of "
             "~1,089 symbols have an implausible (>3x single-day) price jump somewhere in "
             "their pre-2008 history -- almost certainly unadjusted splits/mergers/symbol "
             "reuse in that older Yahoo Finance data, not real moves (e.g. KANSAINER, ~40x "
             "between May 2004 and June 2005). Without this, such a stock dominates the "
             "top-N ranking for however many months its lookback window straddles the bad "
             "jump, producing a fabricated 'exceptional' period. On by default -- turn off "
             "to see the raw, unfiltered behavior."
    )
    max_trailing_return_pct = None
    if use_return_sanity_filter:
        sync_universe_filter_widget("app_sanity_pct", "sanity_pct", universe_label, 500.0)
        max_trailing_return_pct = st.slider(
            "Max trailing return (%)", min_value=100.0, max_value=2000.0, value=500.0, step=50.0,
            key="app_sanity_pct", on_change=_save_universe_filter_choice,
            args=("app_sanity_pct", "sanity_pct", universe_label),
            help="500% = 6x over the lookback window. Real momentum winners can legitimately "
                 "run a few hundred percent; the flagged artifacts are typically 1,000%+, "
                 "often 10x-100x+."
        )

    sync_universe_filter_widget("app_52w_filter", "52w_filter", universe_label, False)
    use_52w_high_filter = st.checkbox(
        "52-week high filter", value=False, key="app_52w_filter",
        on_change=_save_universe_filter_choice, args=("app_52w_filter", "52w_filter", universe_label),
        help="Excludes a stock trading more than X% below its own trailing 52-week high, e.g. "
             "10% requires the current price to be at least 90% of that high. A trend-"
             "confirmation filter: a stock can show a strong trailing return while having "
             "already rolled over materially from its peak -- this keeps only names making "
             "(or near) new highs. Computed from real DAILY prices (not the monthly/weekly "
             "grid everything else here uses), since a resample would understate the true high."
    )
    max_drawdown_from_52w_high_pct = None
    if use_52w_high_filter:
        sync_universe_filter_widget("app_52w_pct", "52w_pct", universe_label, 10.0)
        max_drawdown_from_52w_high_pct = st.slider(
            "Max drawdown from 52-week high (%)", min_value=0.0, max_value=50.0, value=10.0, step=1.0,
            key="app_52w_pct", on_change=_save_universe_filter_choice,
            args=("app_52w_pct", "52w_pct", universe_label),
            help="52-week high of 100 with a 10% max drawdown requires the stock to be trading "
                 "at 90 or above. 0% is the strict case: the stock must be AT OR ABOVE its prior "
                 "52-week high today -- a genuine new high, not just close to one.",
        )

    # Balance-sheet debt screen (all non-US universes): latest-annual debt
    # ratio from data/fundamentals/{ca,in}_debt_ratio.csv (Yahoo balance
    # sheets via scripts/download_{ca,in}_debt_fundamentals.py). Names
    # without data (CDRs, Yahoo gaps) are exempt.
    use_debt_filter = False
    max_debt_ratio_pct = None
    debt_metric = "Debt / Equity"
    debt_ratio_series = None
    if not is_us_universe(universe_label):
        sync_universe_filter_widget("app_debt_filter", "debt_filter", universe_label, False)
        use_debt_filter = st.checkbox(
            "Debt-ratio filter", value=False, key="app_debt_filter",
            on_change=_save_universe_filter_choice, args=("app_debt_filter", "debt_filter", universe_label),
            help="Excludes names whose latest-annual debt ratio is at/above the "
                 "threshold below, before ranking (Debt / Equity by default). Names "
                 "without balance-sheet data are exempt (fail-open). Current snapshot "
                 "applied across all history, like the universe lists -- not "
                 "point-in-time fundamentals. Off by default in both Monthly and "
                 "Weekly modes -- turn on to apply."
        )
        if use_debt_filter:
            sync_universe_filter_widget("app_debt_metric", "debt_metric", universe_label, "Debt / Equity")
            debt_metric = st.selectbox(
                "Debt metric", ["Debt / Assets", "Debt / Equity", "Liabilities / Assets"], index=1,
                key="app_debt_metric", on_change=_save_universe_filter_choice,
                args=("app_debt_metric", "debt_metric", universe_label),
                help="Debt / Equity = total debt / stockholders' equity (default). Definitions "
                     "differ wildly for banks/utilities -- pick deliberately."
            )
            sync_universe_filter_widget("app_debt_pct", "debt_pct", universe_label, 20.0)
            max_debt_ratio_pct = st.number_input(
                "Max debt ratio (%)", min_value=0.0, value=20.0, step=1.0, key="app_debt_pct",
                on_change=_save_universe_filter_choice, args=("app_debt_pct", "debt_pct", universe_label),
                help="Only names at or below this % pass (e.g. 20 = debt/assets <= 20%)."
            )
            if is_merged_universe(universe_label):
                # Combined prefixed series: CA leg from the CA file, IN leg
                # from the IN file (merged columns are IN_/CA_-prefixed).
                _ca_ratios = cached_load_ca_debt_ratios(debt_metric)
                _ca_ratios.index = [f"CA_{s}" for s in _ca_ratios.index]
                _in_ratios = cached_load_in_debt_ratios(debt_metric)
                _in_ratios.index = [f"IN_{s}" for s in _in_ratios.index]
                debt_ratio_series = pd.concat([_ca_ratios, _in_ratios])
            elif is_ca_universe(universe_label):
                debt_ratio_series = cached_load_ca_debt_ratios(debt_metric)
            else:
                debt_ratio_series = cached_load_in_debt_ratios(debt_metric)
            _n_pass = int((debt_ratio_series <= max_debt_ratio_pct).sum())
            st.caption(
                f"{_n_pass} of {len(debt_ratio_series)} names with data pass "
                f"{debt_metric} < {max_debt_ratio_pct:g}%; no-data names are exempt."
            )

    # EBITDA QoQ growth screen (India + Canada data via Yahoo quarterly
    # statements -- scripts/download_ebitda_fundamentals.py). Latest
    # reported quarter vs prior quarter, 45-day filing lag in the engine.
    # Names without two reported quarters (banks often report no EBITDA,
    # and all history before the fetched window) are exempt. US universes
    # have no EBITDA dataset here, so the filter is not offered there.
    use_ebitda_filter = False
    min_ebitda_qoq_growth_pct = None
    ebitda_wide = None
    if not is_us_universe(universe_label):
        sync_universe_filter_widget("app_ebitda_filter", "ebitda_filter", universe_label, False)
        use_ebitda_filter = st.checkbox(
            "EBITDA QoQ growth filter", value=False, key="app_ebitda_filter",
            on_change=_save_universe_filter_choice, args=("app_ebitda_filter", "ebitda_filter", universe_label),
            help="Excludes names whose latest reported quarter's Normalized EBITDA did not grow "
                 "at least the threshold below vs the prior reported quarter (quarters ended "
                 ">=45 days before each rebalance; per-symbol fiscal calendars). Data: Yahoo "
                 "quarterly statements for NSE (.NS) + TSX (.TO) names, last ~5 quarters only -- "
                 "earlier history and names without an EBITDA row (most banks) are exempt "
                 "(fail-open). Raw QoQ (not YoY) -- seasonal quarters will churn in and out."
        )
        if use_ebitda_filter:
            sync_universe_filter_widget("app_ebitda_pct", "ebitda_pct", universe_label, 0.0)
            min_ebitda_qoq_growth_pct = st.slider(
                "Min EBITDA QoQ growth (%)", min_value=-50.0, max_value=100.0, value=0.0, step=5.0,
                key="app_ebitda_pct", on_change=_save_universe_filter_choice,
                args=("app_ebitda_pct", "ebitda_pct", universe_label),
                help="0% = latest quarter's EBITDA must be above the prior quarter's. "
                     "Negative values only exclude sharp contractions."
            )
            _ew = cached_load_ebitda_wide()
            if not _ew.empty:
                if is_merged_universe(universe_label):
                    ebitda_wide = _ew
                elif is_ca_universe(universe_label):
                    ebitda_wide = _ew[[c for c in _ew.columns if c.startswith("CA_")]].rename(
                        columns=lambda c: c[3:])
                else:
                    ebitda_wide = _ew[[c for c in _ew.columns if c.startswith("IN_")]].rename(
                        columns=lambda c: c[3:])
                st.caption(
                    f"EBITDA history on file: quarters {ebitda_wide.index.min().date()} to "
                    f"{ebitda_wide.index.max().date()} ({ebitda_wide.shape[1]} symbols with data; "
                    "names without two reported quarters are exempt)."
                )
            else:
                st.caption("No EBITDA data file yet (data/fundamentals/ebitda_quarterly.csv) — "
                           "filter exempts everything until the weekly fetch runs it.")

    st.header("Universe & data")
    sync_universe_filter_widget("app_price_col", "price_col", universe_label, "Adj Close")
    price_col = st.selectbox(
        "Price field", ["Adj Close", "Close"], index=0, key="app_price_col",
        on_change=_save_universe_filter_choice, args=("app_price_col", "price_col", universe_label))
    sync_min_price_widget("app_min_price", universe_label, default_min_price_for_universe(universe_label))
    min_price = st.number_input(
        f"Minimum price filter ({currency_for_universe(universe_label)})", min_value=0.0,
        # Per-universe default: Rs 10 (NSE) / $1 (US & Canada) / $0 (CDRs,
        # fractional units -- see backtest_engine.default_min_price_for_universe).
        # Per-universe default (sync_min_price_widget); the ranking table in
        # All trades uses this same value.
        value=default_min_price_for_universe(universe_label), step=5.0,
        key="app_min_price", on_change=_save_min_price_choice,
        args=("app_min_price", universe_label),
    )
    sync_universe_filter_widget("app_membership", "membership", universe_label, True)
    use_membership_filter = st.checkbox(
        "Enforce point-in-time index membership", value=True, key="app_membership",
        on_change=_save_universe_filter_choice, args=("app_membership", "membership", universe_label),
        disabled=is_non_india or universe_label != "Nifty 500",
        help="If off, every stock ever downloaded is treated as always investable "
             "(survivorship-biased). If on, only stocks that were actually Nifty 500 "
             "constituents as of each rebalance date are eligible. This calendar is "
             "Nifty 500-only, so the toggle only applies to the Nifty 500 universe "
             "(every other universe uses its current-constituents snapshot -- applying "
             "the Nifty 500 calendar there would silently drop non-Nifty-500 names)."
    )
    if is_non_india or universe_label != "Nifty 500":
        use_membership_filter = False
    sync_universe_filter_widget("app_log_scale", "log_scale", universe_label, True)
    log_scale = st.checkbox("Log scale equity curve", value=True, key="app_log_scale",
                            on_change=_save_universe_filter_choice,
                            args=("app_log_scale", "log_scale", universe_label))

    sync_universe_filter_widget("app_custom_start", "custom_start", universe_label, False)
    use_custom_start = st.checkbox(
        "Custom start date", value=False, key="app_custom_start",
        on_change=_save_universe_filter_choice, args=("app_custom_start", "custom_start", universe_label),
        help="Shows what the backtest would look like if you'd started investing on a "
             "specific date, instead of from the earliest available history. The ranking "
             f"lookback still uses real price history from BEFORE this date (so the first "
             f"{period_word} after it is ranked correctly, not cold-started) -- only the "
             "displayed performance, trade log, and rebalance count are re-based to begin "
             "from this date, as if capital were first deployed then."
    )
    custom_start_date = None
    if use_custom_start:
        sync_universe_filter_widget("app_custom_start_date", "custom_start_date", universe_label, pd.Timestamp.today() - pd.DateOffset(years=5))
        custom_start_date = st.date_input(
            "Start date", value=pd.Timestamp.today() - pd.DateOffset(years=5),
            key="app_custom_start_date", on_change=_save_universe_filter_choice,
            args=("app_custom_start_date", "custom_start_date", universe_label),
            min_value=pd.Timestamp("1998-01-01"),
            help="As far back as 1998-01-01 -- this app's actual price history. Without an "
                 "explicit min_value, Streamlit's date picker defaults to roughly 10 years "
                 "before the date above, which cut this off around 2011.",
        )

    st.header("Compare against a mutual fund")
    sync_universe_filter_widget("app_fund_choice", "compare_fund", universe_label, "None")
    fund_choice = st.selectbox(
        "Mutual fund (optional)", ["None"] + list(MUTUAL_FUNDS.keys()),
        key="app_fund_choice", on_change=_save_universe_filter_choice,
        args=("app_fund_choice", "compare_fund", universe_label),
        format_func=lambda n: n if n == "None" else f"[{MUTUAL_FUNDS[n]['category']}] {n}",
        help="Adds one Direct Growth mutual fund scheme alongside the Nifty 500 benchmark, "
             "everywhere the benchmark is shown -- KPIs, equity curve, drawdown. A hand-picked "
             "list of well-known funds (not exhaustive or AUM-ranked), Direct Growth only (not "
             "Regular, which carries distributor commission drag). Source: api.mfapi.in. If the "
             "fund's history starts later than the strategy's, its line/stats simply begin later "
             "-- combine with Custom start date above for an apples-to-apples window."
    )
    compare_fund = fund_choice if fund_choice != "None" else None

    st.header("MTF Leverage Overlay")
    sync_universe_filter_widget("app_leverage", "leverage", universe_label, False)
    use_leverage = st.checkbox(
        "Enable MTF leverage overlay", value=False, disabled=is_non_india, key="app_leverage",
        on_change=_save_universe_filter_choice, args=("app_leverage", "leverage", universe_label),
        help="Optional, two-stage drawdown-triggered leverage: adds extra MTF (Margin Trading "
             "Facility) exposure after a bad month, and more after a second bad month soon "
             "after, on top of the strategy's own returns. Applied IN PLACE to the strategy's "
             "returns -- like the stoploss/T+1 execution overlays above, this changes the same "
             "'Momentum strategy' line everywhere (KPIs, equity curve, trade log), rather than "
             "adding a separate comparison line. Toggle it on/off to compare with vs. without. "
             "MTF is an Indian broker product charged in Rs, so this overlay is unavailable "
             "for non-Indian universes."
    )
    if is_non_india:
        use_leverage = False
    if use_leverage:
        sync_universe_filter_widget("app_lev_trig1", "lev_trigger1", universe_label, 7.0)
        lev_trigger1_pct = st.slider(
            "Leg 1 trigger: month return <= -X%", min_value=1.0, max_value=30.0, value=7.0, step=0.5,
            key="app_lev_trig1", on_change=_save_universe_filter_choice,
            args=("app_lev_trig1", "lev_trigger1", universe_label),
            help="A month with return at or below negative this % adds the first leg of leverage."
        )
        sync_universe_filter_widget("app_lev_leg1", "lev_leg1", universe_label, 50.0)
        lev_leg1_pct = st.slider(
            "Leg 1 leverage added (%)", min_value=5.0, max_value=200.0, value=50.0, step=5.0,
            key="app_lev_leg1", on_change=_save_universe_filter_choice,
            args=("app_lev_leg1", "lev_leg1", universe_label),
            help="Extra exposure added as a fraction of current equity, e.g. 50% means 150% total exposure."
        )
        sync_universe_filter_widget("app_lev_trig2", "lev_trigger2", universe_label, 5.0)
        lev_trigger2_pct = st.slider(
            "Leg 2 trigger: another month return <= -X% within 2 months of leg 1", min_value=1.0,
            key="app_lev_trig2", on_change=_save_universe_filter_choice,
            args=("app_lev_trig2", "lev_trigger2", universe_label),
            max_value=30.0, value=5.0, step=0.5,
            help="Within the 2 months AFTER leg 1's trigger month, a further month at or below "
                 "negative this % adds a second leg -- fires at most once per leg-1 cycle."
        )
        sync_universe_filter_widget("app_lev_leg2", "lev_leg2", universe_label, 50.0)
        lev_leg2_pct = st.slider(
            "Leg 2 leverage added (%)", min_value=5.0, max_value=200.0, value=50.0, step=5.0,
            key="app_lev_leg2", on_change=_save_universe_filter_choice,
            args=("app_lev_leg2", "lev_leg2", universe_label),
            help="Additional exposure on top of leg 1, e.g. 50%+50% = 200% total exposure while both are active."
        )
        sync_universe_filter_widget("app_lev_hold_mode", "lev_hold_mode", universe_label, "Fixed number of months")
        lev_hold_mode_label = st.radio(
            "Hold duration", ["Fixed number of months", "Until recovery above previous ATH"], index=0,
            key="app_lev_hold_mode", on_change=_save_universe_filter_choice,
            args=("app_lev_hold_mode", "lev_hold_mode", universe_label),
            help="Fixed months: each leg independently expires N months after its own trigger. "
                 "ATH recovery: a leg stays active until the strategy's OWN (unleveraged) NAV "
                 "recovers to X% above its all-time-high as of that leg's trigger month -- can "
                 "run much longer than a fixed window during a slow recovery."
        )
        lev_hold_mode = "fixed_months" if lev_hold_mode_label.startswith("Fixed") else "ath_recovery"
        lev_hold_months = 6
        lev_recovery_pct = 0.0
        if lev_hold_mode == "fixed_months":
            sync_universe_filter_widget("app_lev_hold_months", "lev_hold_months", universe_label, 6)
            lev_hold_months = st.slider("Hold duration (months)", min_value=1, max_value=36, value=6, step=1,
                                        key="app_lev_hold_months", on_change=_save_universe_filter_choice,
                                        args=("app_lev_hold_months", "lev_hold_months", universe_label))
        else:
            sync_universe_filter_widget("app_lev_recovery", "lev_recovery", universe_label, 0.0)
            lev_recovery_pct = st.slider(
                "Recovery above previous ATH to revert (%)", min_value=0.0, max_value=50.0, value=0.0, step=1.0,
                key="app_lev_recovery", on_change=_save_universe_filter_choice,
                args=("app_lev_recovery", "lev_recovery", universe_label),
                help="0 = reverts as soon as the strategy's NAV merely reclaims its old high."
            )
        sync_universe_filter_widget("app_lev_interest", "lev_interest", universe_label, 10.0)
        lev_annual_interest_pct = st.number_input(
            "MTF interest rate (% per year)", min_value=0.0, value=10.0, step=0.5,
            key="app_lev_interest", on_change=_save_universe_filter_choice,
            args=("app_lev_interest", "lev_interest", universe_label),
            help="Charged monthly on the borrowed (leveraged) amount, deducted from equity "
                 "regardless of that month's P&L."
        )

    st.header("Costs & taxes (India)")
    sync_universe_filter_widget("app_costs", "costs_taxes", universe_label, False)
    apply_costs_taxes = st.checkbox(
        "Apply transaction costs & capital gains tax", value=False, disabled=is_non_india, key="app_costs",
        on_change=_save_universe_filter_choice, args=("app_costs", "costs_taxes", universe_label),
        help="Simulates STT, stamp duty, exchange charges, slippage, and STCG/LTCG tax "
             "(with loss carryforward) on every trade implied by the rebalances above. "
             "Approximate -- not tax advice. These are Indian rules (Rs, STT, Indian "
             "capital-gains rates), so this simulation is unavailable for non-Indian universes -- "
             "those results here are gross, before any local transaction costs or taxes."
    )
    if is_non_india:
        apply_costs_taxes = False
    if apply_costs_taxes and use_stoploss:
        st.caption(
            "Note: this cost/tax simulation only sees rebalance-level entries/exits, not the "
            "intra-period stops and re-entries the stoploss overlay adds to the return curve -- "
            "so it under-counts real trading costs/tax events while stoploss is on."
        )
    with st.expander("Cost & tax assumptions", expanded=False):
        sync_universe_filter_widget("app_cost_capital", "cost_capital", universe_label, 1_000_000.0)
        capital_base = st.number_input(
            f"Capital base ({_ccy})", min_value=100_000.0, value=1_000_000.0, step=100_000.0,
            key="app_cost_capital", on_change=_save_universe_filter_choice,
            args=("app_cost_capital", "cost_capital", universe_label),
            help="Needed to convert % gains into absolute rupees for the LTCG exemption threshold."
        )
        sync_universe_filter_widget("app_cost_slippage", "cost_slippage", universe_label, 0.15)
        slippage_pct = st.number_input("Slippage / market impact, one-way (%)", min_value=0.0, value=0.15, step=0.05, key="app_cost_slippage", on_change=_save_universe_filter_choice,
        args=("app_cost_slippage", "cost_slippage", universe_label))
        sync_universe_filter_widget("app_cost_stt", "cost_stt", universe_label, 0.10)
        stt_pct = st.number_input("STT, each side (%)", min_value=0.0, value=0.10, step=0.01, key="app_cost_stt", on_change=_save_universe_filter_choice,
        args=("app_cost_stt", "cost_stt", universe_label))
        sync_universe_filter_widget("app_cost_stamp", "cost_stamp", universe_label, 0.015)
        stamp_duty_pct = st.number_input("Stamp duty, buy side (%)", min_value=0.0, value=0.015, step=0.005, format="%.3f", key="app_cost_stamp", on_change=_save_universe_filter_choice,
        args=("app_cost_stamp", "cost_stamp", universe_label))
        sync_universe_filter_widget("app_cost_exchange", "cost_exchange", universe_label, 0.0035)
        exchange_pct = st.number_input("Exchange + SEBI charges, each side (%)", min_value=0.0, value=0.0035, step=0.001, format="%.4f", key="app_cost_exchange", on_change=_save_universe_filter_choice,
        args=("app_cost_exchange", "cost_exchange", universe_label))
        sync_universe_filter_widget("app_cost_brokerage", "cost_brokerage", universe_label, 0.0)
        brokerage_pct = st.number_input("Brokerage, each side (%)", min_value=0.0, value=0.0, step=0.01, key="app_cost_brokerage", on_change=_save_universe_filter_choice,
        args=("app_cost_brokerage", "cost_brokerage", universe_label))
        sync_universe_filter_widget("app_cost_gst", "cost_gst", universe_label, 18.0)
        gst_pct = st.number_input("GST on brokerage+exchange charges (%)", min_value=0.0, value=18.0, step=1.0, key="app_cost_gst", on_change=_save_universe_filter_choice,
        args=("app_cost_gst", "cost_gst", universe_label))
        sync_universe_filter_widget("app_cost_stcg", "cost_stcg", universe_label, 20.0)
        stcg_rate_pct = st.number_input("STCG rate, <12mo holding (%)", min_value=0.0, value=20.0, step=1.0, key="app_cost_stcg", on_change=_save_universe_filter_choice,
        args=("app_cost_stcg", "cost_stcg", universe_label))
        sync_universe_filter_widget("app_cost_ltcg", "cost_ltcg", universe_label, 12.5)
        ltcg_rate_pct = st.number_input("LTCG rate, >=12mo holding (%)", min_value=0.0, value=12.5, step=0.5, key="app_cost_ltcg", on_change=_save_universe_filter_choice,
        args=("app_cost_ltcg", "cost_ltcg", universe_label))
        sync_universe_filter_widget("app_cost_ltcg_exempt", "cost_ltcg_exempt", universe_label, 125_000.0)
        ltcg_exemption = st.number_input(f"LTCG exemption per year ({_ccy})", min_value=0.0, value=125_000.0, step=25_000.0, key="app_cost_ltcg_exempt", on_change=_save_universe_filter_choice,
        args=("app_cost_ltcg_exempt", "cost_ltcg_exempt", universe_label))
        sync_universe_filter_widget("app_cost_cess", "cost_cess", universe_label, 4.0)
        cess_pct = st.number_input("Health & education cess on tax (%)", min_value=0.0, value=4.0, step=1.0, key="app_cost_cess", on_change=_save_universe_filter_choice,
        args=("app_cost_cess", "cost_cess", universe_label))

    st.header("Saved Strategies")
    st.caption(
        "Public feature: save this configuration under a name, and anyone (including you) can "
        "come back and see its entries/exits over the last 6 months plus current positions -- "
        "recomputed every Saturday morning when price data refreshes. Only the CORE parameters "
        "that determine which stocks are held are saved (not cost/tax, leverage, or display "
        "settings)."
    )
    try:
        db_public.init_schema()
        public_db_ok = True
    except db_public.DatabaseNotConfigured:
        public_db_ok = False
        st.info("Saved Strategies isn't configured on this deployment yet.")

    if public_db_ok:
        new_strategy_name = st.text_input("Name for this configuration")
        if st.button("Save this strategy"):
            name = new_strategy_name.strip()
            if not name:
                st.error("Give the strategy a name.")
            elif db_public.strategy_name_exists(name):
                st.error(f"A strategy named '{name}' already exists -- pick a different name.")
            else:
                params = dict(
                    universe=universe_label, rebal_freq=rebal_freq_label,
                    lookback_months=lookback_months, skip_months=skip_months, hold_months=hold_months,
                    n_stocks=n_stocks, min_price=min_price, price_col=price_col,
                    use_membership_filter=use_membership_filter, weighting_mode=weighting_mode,
                    use_exit_band=use_exit_band, exit_band_pct=exit_band_pct,
                    use_regime_filter=use_regime_filter, gold_entry_lookback=gold_entry_lookback,
                    gold_exit_lookback=gold_exit_lookback, max_volatility_pct=max_volatility_pct,
                    use_risk_adjusted=use_risk_adjusted, max_trailing_return_pct=max_trailing_return_pct,
                    max_drawdown_from_52w_high_pct=max_drawdown_from_52w_high_pct,
                    max_debt_ratio_pct=max_debt_ratio_pct, debt_metric=debt_metric,
                    min_ebitda_qoq_growth_pct=min_ebitda_qoq_growth_pct,
                )
                try:
                    _, owner_key = db_public.save_strategy(name, params)
                    st.success(f"Saved '{name}'. Entries/exits appear after the next Saturday refresh.")
                    st.warning("Copy this key now -- needed to delete this strategy later, shown only once:")
                    st.code(owner_key)
                except ValueError as e:
                    st.error(str(e))

        st.divider()
        saved_strategies = db_public.list_strategies()
        view_options = ["(none)"] + [s["name"] for s in saved_strategies]
        view_choice = st.selectbox("View a saved strategy", view_options)
        selected_strategy = (
            next((s for s in saved_strategies if s["name"] == view_choice), None)
            if view_choice != "(none)" else None
        )
    else:
        selected_strategy = None

if selected_strategy is not None:
    with st.container(border=True):
        st.subheader(f"Saved strategy: {selected_strategy['name']}")
        if selected_strategy["last_computed_at"] is None:
            st.info(
                "Not computed yet -- entries/exits and current positions appear after the next "
                "Saturday morning refresh."
            )
        else:
            st.caption(
                f"Last recomputed {selected_strategy['last_computed_at'].strftime('%Y-%m-%d %H:%M UTC')} "
                "-- updates every Saturday morning when price data refreshes from NSE."
            )
            positions = db_public.list_current_positions(selected_strategy["id"])
            events = db_public.list_strategy_events(
                selected_strategy["id"], pd.Timestamp.today() - pd.DateOffset(months=6)
            )
            tab_positions, tab_events, tab_params = st.tabs(
                ["Current positions", "Entries & exits (last 6 months)", "Parameters"]
            )
            with tab_positions:
                if positions:
                    st.dataframe(pd.DataFrame(positions), hide_index=True, width="stretch")
                else:
                    st.caption("No current positions (e.g. parked in GOLDBEES, or no eligible stocks).")
            with tab_events:
                if events:
                    ev_df = pd.DataFrame(events).rename(
                        columns={"event_date": "Date", "symbol": "Symbol", "action": "Action"}
                    )
                    st.dataframe(ev_df, hide_index=True, width="stretch", height=350)
                else:
                    st.caption("No entries/exits in the last 6 months.")
            with tab_params:
                st.json(selected_strategy["parameters"])
        with st.expander("Delete this strategy"):
            owner_key_input = st.text_input("Owner key", type="password", key="delete_owner_key")
            if st.button("Delete", key="delete_strategy_button"):
                if db_public.delete_strategy(selected_strategy["id"], owner_key_input.strip()):
                    st.success("Deleted.")
                    st.rerun()
                else:
                    st.error("Wrong owner key (or already deleted).")
    st.divider()

if is_non_india and not market_data_ok:
    # ensure_stock_data_for_universe() already warned in the sidebar -- without
    # this market's price files there is nothing to backtest, and load_prices
    # would just raise.
    st.stop()

monthly_prices = cached_load_prices(price_col, price_freq, stocks_dir)
# Exclude the in-progress period (future calendar label, partial data) from
# the whole backtest: KPIs, equity curve, yearly table, holdings and trades
# then all end at the last COMPLETED period, consistently -- instead of only
# the "Latest month" widget special-casing it (see drop_incomplete_periods).
monthly_prices = drop_incomplete_periods(monthly_prices)

membership = None
if use_membership_filter and not is_non_india and universe_label == "Nifty 500":
    membership = cached_load_membership(
        tuple(monthly_prices.index.values), tuple(monthly_prices.columns)
    )

bench_px = cached_load_benchmark(price_col, price_freq, bench_file)
gold_px = cached_load_gold(price_col) if use_regime_filter else None

daily_close, daily_open = (
    cached_load_daily_prices(price_col, stocks_dir) if (use_52w_high_filter or use_stoploss or use_execution_lag) else (None, None)
)

strat_rets, holdings_history, rankings_history = run_backtest(
    monthly_prices, membership, lookback_months, skip_months, hold_months, n_stocks, min_price,
    use_exit_band, exit_band_pct,
    use_regime_filter, bench_px, gold_px, gold_entry_lookback, gold_exit_lookback,
    weighting_mode, allowed_symbols,
    max_volatility_pct=max_volatility_pct, use_risk_adjusted=use_risk_adjusted,
    max_trailing_return_pct=max_trailing_return_pct,
    daily_prices_for_52w_high=daily_close if use_52w_high_filter else None,
    max_drawdown_from_52w_high_pct=max_drawdown_from_52w_high_pct,
    debt_ratio_series=debt_ratio_series,
    max_debt_ratio_pct=max_debt_ratio_pct,
    ebitda_wide=ebitda_wide,
    min_ebitda_qoq_growth_pct=min_ebitda_qoq_growth_pct,
    return_rankings=True,
)

if use_stoploss or use_execution_lag:
    if use_stoploss:
        stoploss_overlay = apply_stoploss(
            monthly_prices, daily_close, daily_open, holdings_history, stoploss_pct, max_reentries,
            resample_freq=price_freq,
        )
        for m_date, r in stoploss_overlay.items():
            if m_date in strat_rets.index:
                strat_rets.loc[m_date] = r
    if use_execution_lag:
        exec_lag_overlay = apply_execution_lag(
            monthly_prices, daily_close, daily_open, holdings_history, resample_freq=price_freq
        )
        for m_date, r in exec_lag_overlay.items():
            if m_date in strat_rets.index:
                strat_rets.loc[m_date] = r

leverage_result = None
if use_leverage and len(strat_rets) > 0:
    leverage_result = apply_mtf_leverage(
        strat_rets, lev_trigger1_pct, lev_leg1_pct, lev_trigger2_pct, lev_leg2_pct,
        lev_hold_mode, lev_hold_months, lev_recovery_pct, lev_annual_interest_pct,
    )
    strat_rets = leverage_result["leveraged_rets"]

bench_rets = bench_px.pct_change().reindex(strat_rets.index).dropna()
strat_rets = strat_rets.reindex(bench_rets.index)

if custom_start_date is not None:
    start_ts = pd.Timestamp(custom_start_date)
    strat_rets = strat_rets[strat_rets.index >= start_ts]
    bench_rets = bench_rets[bench_rets.index >= start_ts]
    holdings_history = [(d, h) for d, h in holdings_history if d >= start_ts]
    if len(strat_rets) == 0:
        st.warning(
            f"No rebalances fall on or after {start_ts.date()} -- pick an earlier start date, "
            "or the strategy's data doesn't extend that recently."
        )
        st.stop()

perf_freq = 52 if is_weekly else 12
strat_stats = perf_stats(strat_rets, freq=perf_freq)
bench_stats = perf_stats(bench_rets, freq=perf_freq)

fund_rets = None
fund_stats = None
if compare_fund is not None:
    fund_nav = cached_load_mutual_fund_nav(compare_fund).resample(price_freq).last()
    fund_rets = fund_nav.pct_change().dropna()
    if custom_start_date is not None:
        fund_rets = fund_rets[fund_rets.index >= pd.Timestamp(custom_start_date)]
    if len(fund_rets) > 1:
        fund_stats = perf_stats(fund_rets, freq=perf_freq)
    else:
        st.sidebar.warning(f"{compare_fund}: no data in the selected window.")
        fund_rets = None

cost_tax_result = None
post_cost_stats = None
post_tax_stats = None
if apply_costs_taxes and len(strat_rets) > 0:
    cost_tax_result = simulate_costs_and_taxes(
        monthly_prices, strat_rets, holdings_history, n_stocks,
        cost=CostParams(
            slippage_pct=slippage_pct, stt_buy_pct=stt_pct, stt_sell_pct=stt_pct,
            stamp_duty_pct=stamp_duty_pct, exchange_charges_pct=exchange_pct,
            brokerage_pct=brokerage_pct, gst_pct=gst_pct,
        ),
        tax=TaxParams(
            capital_base_rs=capital_base, stcg_rate_pct=stcg_rate_pct, ltcg_rate_pct=ltcg_rate_pct,
            ltcg_exemption_rs=ltcg_exemption, cess_pct=cess_pct,
        ),
    )
    post_cost_stats = perf_stats(cost_tax_result["nav_post_cost"].pct_change().dropna(), freq=perf_freq)
    post_tax_stats = perf_stats(cost_tax_result["nav_net"].pct_change().dropna(), freq=perf_freq)

if custom_start_date is not None:
    st.info(
        f"Showing results as if capital were first deployed on **{pd.Timestamp(custom_start_date).date()}** "
        f"({len(holdings_history)} rebalances since). Ranking still uses real price history from "
        "before this date, so the first rebalance shown isn't cold-started."
    )

# --- Shared strategy state -------------------------------------------------
# Computed once, before the action bar and the tabs: the Place orders action,
# the All trades log and the Portfolio tab all need the same completed-rebalance
# target and rank/zone annotations.
# Per-universe saved value (Canada 500 defaults to CAD 5,000, others
# 1,000,000); manual edits are remembered per universe for this session.
trade_log_default = sync_portfolio_size_widget("trade_log_capital", universe_label)
trade_log_capital = st.number_input(
    f"Portfolio size for quantity sizing ({_ccy})", min_value=1_000.0, value=trade_log_default,
    step=1_000.0 if (universe_label == "Canada 500" or is_merged_universe(universe_label)) else 100_000.0, key="trade_log_capital",
    on_change=_save_portfolio_size_choice, args=("trade_log_capital", universe_label),
    help="Used for trade-log share quantities and as the order-preview fallback "
         "capital. Live broker sizing always uses actual holdings value (cash ignored). "
         "Saved per universe for this browser session (Canada 500 defaults to CAD 5,000); "
         "a fresh session starts again from the default."
)
today_ts = pd.Timestamp.today().normalize()
complete_holdings = [(d, h) for d, h in holdings_history if d <= today_ts] or holdings_history
last_date, last_holdings = complete_holdings[-1] if complete_holdings else (None, [])
trade_trading_dates = (
    daily_close.index if daily_close is not None
    else cached_load_daily_prices(price_col, stocks_dir)[0].index
)
_past_last = (trade_trading_dates[trade_trading_dates <= last_date]
              if last_date is not None else trade_trading_dates[:0])
actual_last = _past_last.max() if len(_past_last) else last_date
exit_rank = n_stocks
if use_exit_band and exit_band_pct > 0:
    exit_rank = max(n_stocks, int(round(n_stocks * (1 + exit_band_pct / 100.0))))
# BUY = top N, HOLD = next N (switch-in candidates), SELL = beyond that.
zone_hold_rank = max(2 * n_stocks, exit_rank)
rank_info = rank_annotations(rankings_history, n_stocks, zone_hold_rank)

st.divider()
st.markdown("**Strategy actions**")
_is_ca_broker = is_ca_universe(universe_label)
_broker_label = "SnapTrade" if _is_ca_broker else "Kotak Neo"
_action_l, _action_r = st.columns([1, 1])
with _action_l:
    if st.button(f"📋 Place orders ({_broker_label})", key="place_orders_btn",
                 width="stretch",
                 disabled=is_us_universe(universe_label) or is_merged_universe(universe_label)
                          or last_holdings == ["GOLD"] or not complete_holdings,
                 help="Connect to this universe's broker, preview live holdings vs the "
                      "current target in one table, then queue the sell/buy orders."):
        # Fresh diff every time the dialog is (re)opened.
        st.session_state.pop("kotak_preview", None)
        st.session_state.pop("ws_preview", None)
        st.session_state.pop("snap_preview", None)
        st.session_state.pop("current_holdings_broker_cache", None)
        st.session_state["show_kotak_dialog"] = True
        st.session_state["kotak_dialog_rerun_token"] = False
        if _is_ca_broker:
            _snaptrade_orders_dialog(
                target=last_holdings, asof_date=actual_last,
                n_stocks=n_stocks, capital=trade_log_capital, rank_info=rank_info,
            )
        else:
            _kotak_orders_dialog(
                target=last_holdings, asof_date=actual_last,
                n_stocks=n_stocks, capital=trade_log_capital, rank_info=rank_info,
            )
    elif (st.session_state.get("show_kotak_dialog")
          and st.session_state.get("kotak_dialog_rerun_token")):
        if _is_ca_broker:
            _snaptrade_orders_dialog(
                target=last_holdings, asof_date=actual_last,
                n_stocks=n_stocks, capital=trade_log_capital, rank_info=rank_info,
            )
        else:
            _kotak_orders_dialog(
                target=last_holdings, asof_date=actual_last,
                n_stocks=n_stocks, capital=trade_log_capital, rank_info=rank_info,
            )
    elif st.session_state.get("show_kotak_dialog"):
        st.session_state["show_kotak_dialog"] = False
    if is_merged_universe(universe_label):
        st.caption("Combined Canada + Nifty universes span two brokers/markets — no single-broker "
                   "execution; use the CSV order lists (All trades → Download) per market.")
    elif is_us_universe(universe_label):
        st.caption("US universes use the Manual page / CSV order lists.")
with _action_r:
    if st.button("🔄 Refresh price data to latest", width="stretch",
                 help="Download the latest data-v1 Release zip for this universe's market "
                      "and replace the local price files, then reload. Takes ~30s-2min."):
        with st.spinner(f"Downloading latest {stocks_dir.name} prices from the data-v1 Release..."):
            try:
                refresh_stock_data_for_universe(universe_label)
            except Exception as _refresh_e:
                st.error(f"Data refresh failed ({_refresh_e}) -- existing local data was kept. "
                         "Check network/GitHub, or run the weekly workflow from GitHub Actions, then retry.")
            else:
                st.cache_data.clear()
                st.success("Prices refreshed to the latest Release data -- reloading...")
                st.rerun()
st.divider()

tab_performance, tab_trades, tab_portfolio, tab_data = st.tabs(
    ["Performance", "All trades", "Portfolio", "Data coverage"]
)

with tab_performance:
    if len(strat_rets) > 0:
        # strat_rets.index[-1] can be an IN-PROGRESS period -- resample() labels
        # a period by its calendar end (e.g. "2026-10-31") even when only the
        # first few days of that month/week have actually happened yet, since
        # it just takes the LAST available row inside that bucket. Showing
        # that partial period as "the latest return" is misleading (a tiny
        # number from a few days, not a real rebalance result) -- so prefer
        # the latest period whose calendar end has actually passed. This is
        # purely a resample-bucketing artifact, NOT a data-freshness signal --
        # e.g. with good up-to-date data checked a few days before month-end,
        # the latest COMPLETE month is naturally last month, same as it would
        # be for anyone's real brokerage statement.
        today = pd.Timestamp.today().normalize()
        complete_periods = strat_rets.index[strat_rets.index <= today]
        is_partial = len(complete_periods) < len(strat_rets)
        last_period_date = complete_periods[-1] if len(complete_periods) > 0 else strat_rets.index[-1]
        last_strat_ret = strat_rets.loc[last_period_date]
        last_bench_ret = bench_rets.loc[last_period_date] if last_period_date in bench_rets.index else float("nan")
        st.subheader(f"Latest {period_word}'s return")
        lcol1, lcol2, lcol3 = st.columns(3)
        lcol1.metric(
            f"Strategy, {period_word} ending {last_period_date.date()}", fmt_pct(last_strat_ret),
            delta=fmt_pct(last_strat_ret - last_bench_ret) + " vs bench" if pd.notna(last_bench_ret) else None,
        )
        lcol2.metric(f"{bench_label} benchmark", fmt_pct(last_bench_ret))
        if is_partial:
            st.caption(
                f"The current {period_word} is still in progress (not yet a complete rebalance "
                f"period) -- showing the last COMPLETE {period_word} instead."
            )

        # Data freshness is a SEPARATE question from the above -- checked
        # against the raw (unresampled) benchmark file's own last row, since a
        # resample label (monthly_prices.index.max()) is always a calendar
        # period-end and can't tell stale data from "the current period just
        # hasn't finished yet" (exactly the bug the is_partial logic above
        # works around).
        try:
            raw_bench = pd.read_csv(INDEX_DIR / bench_file, index_col=0, parse_dates=True)
            data_as_of = raw_bench.index.max()
        except Exception:
            data_as_of = monthly_prices.index.max()
        lcol3.metric("Price data as of", str(data_as_of.date()))
        days_stale = (today - data_as_of).days
        if days_stale > 10:
            st.warning(
                f"Price data is {days_stale} days old -- this app only re-fetches fresh data on a "
                "genuinely clean container start, not just a code update. If you expect this week's "
                "data to already be in, the deployed app needs a manual Reboot (Manage app -> "
                "overflow menu -> Reboot app on Streamlit Cloud) to pick it up."
            )
    st.subheader("Performance")
    cols = st.columns(5)
    labels = ["CAGR", "Volatility", "Sharpe", "MaxDrawdown", "TotalReturn"]
    for col, label in zip(cols, labels):
        fmt = fmt_ratio if label == "Sharpe" else fmt_pct
        strat_v = strat_stats[label]
        bench_v = bench_stats[label]
        delta = None
        if label not in ("MaxDrawdown",) and not pd.isna(strat_v) and not pd.isna(bench_v):
            delta = f"{fmt(strat_v - bench_v) if label != 'Sharpe' else fmt_ratio(strat_v - bench_v)} vs bench"
        col.metric(label, fmt(strat_v), delta=delta)
        col.caption(f"Benchmark: {fmt(bench_v)}")
        if fund_stats is not None:
            col.caption(f"{compare_fund}: {fmt(fund_stats[label])}")

    if post_tax_stats is not None:
        st.caption("Gross (pre-cost, pre-tax) shown above. Post-cost and post-cost-and-tax below.")
        cols_pc = st.columns(5)
        for col, label in zip(cols_pc, labels):
            fmt = fmt_ratio if label == "Sharpe" else fmt_pct
            gross_v = strat_stats[label]
            pc_v = post_cost_stats[label]
            delta = None
            if not pd.isna(gross_v) and not pd.isna(pc_v):
                d = pc_v - gross_v
                delta = f"{fmt(d) if label != 'Sharpe' else fmt_ratio(d)} vs gross"
            col.metric(f"{label} (post-cost)", fmt(pc_v), delta=delta)
        cols_pt = st.columns(5)
        for col, label in zip(cols_pt, labels):
            fmt = fmt_ratio if label == "Sharpe" else fmt_pct
            gross_v = strat_stats[label]
            pt_v = post_tax_stats[label]
            delta = None
            if not pd.isna(gross_v) and not pd.isna(pt_v):
                d = pt_v - gross_v
                delta = f"{fmt(d) if label != 'Sharpe' else fmt_ratio(d)} vs gross"
            col.metric(f"{label} (post-tax)", fmt(pt_v), delta=delta)

        st.markdown(
            f"**Total transaction cost paid:** {_ccy} {cost_tax_result['total_cost_rs']:,.0f}  |  "
            f"**Total tax paid:** {_ccy} {cost_tax_result['total_tax_rs']:,.0f}  "
            f"(on a {_ccy} {capital_base:,.0f} capital base)  |  "
            f"**Closed trades:** {len(cost_tax_result['closed_trades'])} "
            f"({cost_tax_result['n_stcg_trades']} short-term, {cost_tax_result['n_ltcg_trades']} long-term)"
        )
    if len(strat_rets) == 0:
        st.warning(
            f"No {period_word}s produced a valid portfolio -- likely `Number of stocks held` is "
            "larger than the number of eligible stocks available early in the sample (a smaller "
            "Universe like Nifty 50 or Alpha 50 makes this more likely). Try lowering it, shortening "
            "the lookback, or picking a larger Universe."
        )
    else:
        strat_cum = (1 + strat_rets).cumprod()

        st.subheader("Investment value")
        # Canada 500 defaults to CAD 5,000 (small personal broker account);
        # other universes keep the existing 1,00,000 default. Edits are kept per
        # universe so switching universes doesn't leak one market's capital into
        # another (same pattern as min price / frequency).
        start_capital_default = sync_start_capital_widget("app_start_capital", universe_label)
        start_capital = st.number_input(
            f"Starting capital ({_ccy})", min_value=1_000.0, value=start_capital_default, step=1_000.0,
            key="app_start_capital",
            on_change=_save_start_capital_choice, args=("app_start_capital", universe_label),
            help="What this becomes today, compounding at the strategy's own gross returns shown below."
        )
        final_value = start_capital * strat_cum.iloc[-1]
        st.metric(
            f"Value today (invested {strat_cum.index[0].date()})", f"{_ccy} {final_value:,.0f}",
            delta=fmt_pct(strat_cum.iloc[-1] - 1) + " total return",
        )

        st.subheader("Equity curve")
        bench_cum = (1 + bench_rets).cumprod()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=strat_cum.index, y=strat_cum.values, name="Momentum strategy (gross)", line=dict(width=2)))
        if cost_tax_result is not None:
            fig.add_trace(go.Scatter(
                x=cost_tax_result["nav_post_cost"].index, y=cost_tax_result["nav_post_cost"].values,
                name="Post-cost", line=dict(width=2, dash="dash"),
            ))
            fig.add_trace(go.Scatter(
                x=cost_tax_result["nav_net"].index, y=cost_tax_result["nav_net"].values,
                name="Post-cost & tax", line=dict(width=2, dash="dot"),
            ))
        fig.add_trace(go.Scatter(x=bench_cum.index, y=bench_cum.values, name=bench_label, line=dict(width=2)))
        if fund_rets is not None:
            fund_cum = (1 + fund_rets).cumprod()
            fig.add_trace(go.Scatter(x=fund_cum.index, y=fund_cum.values, name=compare_fund, line=dict(width=2, dash="dashdot")))
        fig.update_layout(
            yaxis_type="log" if log_scale else "linear",
            yaxis_title=f"Growth of {_ccy} 1",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(t=30, l=10, r=10, b=10),
            height=450,
        )
        st.plotly_chart(fig, width="stretch")

        st.subheader("Drawdown")
        dd = strat_cum / strat_cum.cummax() - 1
        bench_dd = bench_cum / bench_cum.cummax() - 1
        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(x=dd.index, y=dd.values, name="Momentum strategy", fill="tozeroy"))
        fig_dd.add_trace(go.Scatter(x=bench_dd.index, y=bench_dd.values, name=bench_label, line=dict(dash="dot")))
        if fund_rets is not None:
            fund_dd = fund_cum / fund_cum.cummax() - 1
            fig_dd.add_trace(go.Scatter(x=fund_dd.index, y=fund_dd.values, name=compare_fund, line=dict(dash="dashdot")))
        fig_dd.update_layout(
            yaxis_tickformat=".0%",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(t=30, l=10, r=10, b=10),
            height=300,
        )
        st.plotly_chart(fig_dd, width="stretch")

        st.subheader("Year-wise returns and drawdown")
        st.caption(
            "Max drawdown per year is the worst peak-to-trough decline *experienced during* that "
            "year, measured from the running cumulative peak since inception (the peak may have "
            "been set in an earlier year). First/last year may be partial periods."
        )
        yt = yearly_table(strat_rets, bench_rets)

        fig_yr = go.Figure()
        fig_yr.add_trace(go.Bar(x=yt.index, y=yt["strategy_return"], name="Momentum strategy"))
        fig_yr.add_trace(go.Bar(x=yt.index, y=yt["benchmark_return"], name=bench_label))
        fig_yr.update_layout(
            barmode="group",
            yaxis_title="Calendar-year return",
            yaxis_tickformat=".0%",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(t=30, l=10, r=10, b=10),
            height=350,
            xaxis=dict(type="category"),
        )
        st.plotly_chart(fig_yr, width="stretch")

        fig_yr_dd = go.Figure()
        fig_yr_dd.add_trace(go.Bar(x=yt.index, y=yt["strategy_max_drawdown"], name="Momentum strategy"))
        fig_yr_dd.add_trace(go.Bar(x=yt.index, y=yt["benchmark_max_drawdown"], name=bench_label))
        fig_yr_dd.update_layout(
            barmode="group",
            yaxis_title="Max drawdown during year",
            yaxis_tickformat=".0%",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(t=30, l=10, r=10, b=10),
            height=350,
            xaxis=dict(type="category"),
        )
        st.plotly_chart(fig_yr_dd, width="stretch")

        with st.expander("Year-wise table"):
            st.dataframe(yt.style.format("{:.2%}"), height=300)
            st.download_button(
                "Download year-wise table as CSV",
                yt.to_csv().encode("utf-8"),
                file_name="momentum_backtest_yearly.csv",
                mime="text/csv",
            )

        if use_regime_filter and holdings_history:
            with st.expander("GOLDBEES regime timeline"):
                segments = []
                seg_start, seg_regime = holdings_history[0][0], (holdings_history[0][1] == ["GOLD"])
                for date, holdings in holdings_history[1:]:
                    is_gold = holdings == ["GOLD"]
                    if is_gold != seg_regime:
                        segments.append((seg_start, date, "GOLDBEES" if seg_regime else "Momentum"))
                        seg_start, seg_regime = date, is_gold
                segments.append((seg_start, holdings_history[-1][0], "GOLDBEES" if seg_regime else "Momentum"))
                seg_df = pd.DataFrame(segments, columns=["start", "last_rebalance", "regime"])
                n_switches = sum(1 for s in segments if s[2] == "GOLDBEES")
                st.caption(f"{n_switches} switch(es) into GOLDBEES over the backtest period.")
                st.dataframe(seg_df, hide_index=True, height=250)

        if leverage_result is not None:
            with st.expander("MTF leverage overlay: tranche log & interest"):
                total_interest_rs = leverage_result["interest_series"].sum() * capital_base
                st.caption(
                    f"{leverage_result['n_tranches']} tranche(s) triggered over the backtest period. "
                    f"Total interest paid: {_ccy} {total_interest_rs:,.0f} (on a {_ccy} {capital_base:,.0f} capital base)."
                )
                if leverage_result["events"]:
                    ev_df = pd.DataFrame(leverage_result["events"])
                    ev_df["date"] = ev_df["date"].dt.date
                    ev_df["start"] = ev_df["start"].dt.date
                    ev_df["end"] = ev_df["end"].dt.date
                    st.dataframe(
                        ev_df.rename(columns={
                            "date": "Trigger month", "leg": "Leg", "month_return": "Month return",
                            "start": "Active from", "end": "Active until",
                        }).style.format({"Month return": "{:.2%}"}),
                        hide_index=True, height=250,
                    )
                else:
                    st.caption("No leverage triggers with these parameters.")
    with st.expander(f"{period_word.capitalize()}ly returns (strategy vs benchmark)"):
        out = pd.DataFrame({"strategy_return": strat_rets, "benchmark_return": bench_rets})
        st.dataframe(out.style.format("{:.2%}"), height=300)
        st.download_button(
            f"Download {period_word}ly returns as CSV",
            out.to_csv().encode("utf-8"),
            file_name="momentum_backtest_results.csv",
            mime="text/csv",
        )

with tab_trades:
    if len(strat_rets) == 0:
        st.warning("No rebalances produced a trade log with these parameters.")
    else:
        st.subheader("All trades")
        st.caption(
            "Every entry/exit the strategy took, reconstructed as discrete buy/sell orders "
            "(qty sized at 1/N of portfolio value on entry, held until exit). Independent of "
            "the cost/tax settings above -- this is a plain summary of strategy activity. "
            "Still-open positions at the end of the backtest are marked unrealized. "
            "Entry/exit dates are the ACTUAL last trading day of each rebalance period "
            "(not the calendar period-end label, which can fall on a weekend or -- for the "
            "current in-progress period -- in the future), and open positions are those "
            "after the last COMPLETED rebalance: the in-progress period's rebalance hasn't "
            "happened yet, so its intended entries/exits are not shown as trades. Entries/"
            "exits are at rebalance-period closes, before any T+1-execution/stoploss overlay."
        )
        if use_stoploss:
            st.warning(
                "Stoploss is on, but this table still only reflects REBALANCE-level entries/exits "
                "(one row per stock per holding period) -- it does not yet break out the intra-period "
                "stop-outs and re-entries the stoploss overlay simulates for the return curve. "
                "The equity curve and performance stats shown on the Performance tab already "
                "include that activity; this trade log's P&L for a period spanning a stop-out "
                "just won't match it."
            )
        trade_log = build_trade_log(
            monthly_prices, strat_rets, complete_holdings, n_stocks, trade_log_capital,
            trading_dates=trade_trading_dates,
        )
        if trade_log.empty:
            st.caption("No trades yet with these parameters.")
        else:
            n_closed = (trade_log["status"] == "closed").sum()
            n_open = (trade_log["status"] == "open").sum()
            realized_pnl = trade_log.loc[trade_log["status"] == "closed", "pnl_rs"].sum()
            unrealized_pnl = trade_log.loc[trade_log["status"] == "open", "pnl_rs"].sum()
            st.markdown(
                f"**{n_closed} closed** trades (realized P&L: {_ccy} {realized_pnl:,.0f})  |  "
                f"**{n_open} open** positions (unrealized P&L: {_ccy} {unrealized_pnl:,.0f})"
            )
            # Open positions first, ordered by their CURRENT rank (rank 1 =
            # top of the Portfolio-tab stock ranker, same rankings_history
            # the backtest computed -- so the first rows here are exactly
            # the ranker's top 10, in ranker order). Opens with no current
            # rank (e.g. GOLD regime) go last in the open block. Closed
            # trades then follow newest -> oldest, unaffected by rank.
            _is_open_s = trade_log["status"] == "open"
            _cur_rank = trade_log["symbol"].map(
                lambda s: rank_info.get(str(s), {}).get("rank"))
            display_log = (
                trade_log.assign(
                    _is_open=_is_open_s,
                    _open_rank=np.where(_is_open_s, _cur_rank, np.nan),
                )
                .assign(_open_rank=lambda d: d["_open_rank"].fillna(1e9))
                .sort_values(["_is_open", "_open_rank", "entry_date", "symbol"],
                             ascending=[False, True, False, True])
                .drop(columns=["_is_open", "_open_rank"])
            )
            st.caption(
                "Open positions first, in current-rank order (matching the Portfolio "
                "tab ranker's top rows); closed trades follow newest → oldest."
            )
            st.dataframe(
                display_log.style.format({
                    "entry_price": "{:.2f}", "exit_price": "{:.2f}", "qty": "{:.1f}",
                    "pnl_rs": f"{_ccy} {{:,.0f}}", "pnl_pct": "{:.2%}",
                }),
                hide_index=True, height=400,
            )
            st.download_button(
                "Download all trades as CSV",
                display_log.to_csv(index=False).encode("utf-8"),
                file_name="all_trades.csv",
                mime="text/csv",
            )
        if cost_tax_result is not None:
            with st.expander("Trade log (costs & taxes)"):
                trades = cost_tax_result["closed_trades"].copy()
                if not trades.empty:
                    trades["hold_months"] = (trades["hold_days"] / 30.44).round(1)
                    trades["gain_pct_of_capital"] = trades["rupee_gain"] / capital_base
                    st.dataframe(
                        trades[["symbol", "entry_date", "exit_date", "hold_months", "is_ltcg",
                                "rupee_gain", "gain_pct_of_capital"]]
                        .sort_values("exit_date")
                        .style.format({
                            "rupee_gain": f"{_ccy} {{:,.0f}}",
                            "gain_pct_of_capital": "{:.2%}",
                            "hold_months": "{:.1f}",
                        }),
                        height=300,
                    )
                    st.download_button(
                        "Download trade log as CSV",
                        trades.to_csv(index=False).encode("utf-8"),
                        file_name="momentum_backtest_trades.csv",
                        mime="text/csv",
                    )
                st.caption(f"Tax paid by financial year-end ({_ccy}):")
                tax_by_year = cost_tax_result["tax_paid"][cost_tax_result["tax_paid"] > 0]
                if not tax_by_year.empty:
                    st.dataframe(tax_by_year.to_frame("tax_paid_rs").style.format(f"{_ccy} {{:,.0f}}"), height=200)

with tab_portfolio:
    st.subheader("Momentum ranking")
    with st.container(border=True):
        st.caption(
            "Full live ranking of the selected universe's current constituents, using the "
            "SAME sidebar filters as the backtest (frequency, lookback, skip, min price, "
            "ranking method and all data filters). The latest view reuses the backtest's "
            "own last-rebalance ranking, so its top rows are exactly the open positions "
            "in All trades / Current holdings. Background: green BUY, amber HOLD "
            "(switch-in candidates), red SELL beyond the hold zone."
        )
        rank_c1, rank_c2, rank_c3 = st.columns([1, 1, 1])
        with rank_c1:
            use_custom_date = st.checkbox(
                "Check a previous date instead of the latest", value=False,
                key="portfolio_ranker_custom_date",
                help="Snaps to the latest completed period on or before the chosen date.",
            )
        with rank_c2:
            top_n = st.number_input(
                "Highlight top N (BUY zone)", min_value=1, max_value=100,
                value=int(n_stocks), step=1, key="portfolio_ranker_top_n",
            )
        with rank_c3:
            exit_rank_input = st.number_input(
                "Hold zone up to rank", min_value=int(top_n), max_value=500,
                value=int(max(zone_hold_rank, top_n)), step=1, key="portfolio_ranker_exit_rank",
                help="Ranks N+1..this are HOLD (keep if owned, don't buy new); beyond = SELL.",
            )
        custom_as_of_date = None
        if use_custom_date:
            custom_as_of_date = st.date_input(
                "As-of date", value=pd.Timestamp.today() - pd.DateOffset(months=6),
                min_value=pd.Timestamp("1998-01-01"), key="portfolio_ranker_asof",
            )
        _rank_prices = monthly_prices
        if custom_as_of_date is not None:
            _eligible = _rank_prices.index[_rank_prices.index <= pd.Timestamp(custom_as_of_date)]
            if len(_eligible) == 0:
                st.warning(f"No price data on or before {pd.Timestamp(custom_as_of_date).date()} -- pick a later date.")
            else:
                as_of_date = _eligible.max()
        else:
            as_of_date = _rank_prices.index.max() if len(_rank_prices) else None

        if as_of_date is not None:
            # Latest view reuses the ranking run_backtest ALREADY computed at
            # the last rebalance (same membership/filter eligibility), so
            # this table's top N is exactly the open positions shown first
            # in All trades and in Current holdings below -- no second,
            # potentially divergent ranking. A historical date that lands
            # on a backtest rebalance reuses that entry too; other dates
            # fall through to a fresh compute (with membership, like the
            # backtest, instead of the old ranker's unfiltered snapshot).
            _rank_by_date = dict(rankings_history)
            if as_of_date in _rank_by_date:
                ranked = _rank_by_date[as_of_date]
            elif custom_as_of_date is None and rankings_history:
                as_of_date, ranked = rankings_history[-1]
            else:
                ranked = None
            _fell_back = False
            if ranked is None:
                ranked = compute_momentum_ranking(
                    _rank_prices, membership, as_of_date, lookback_months, skip_months, min_price,
                    allowed_symbols,
                    max_volatility_pct=max_volatility_pct, use_risk_adjusted=use_risk_adjusted,
                    max_trailing_return_pct=max_trailing_return_pct,
                    daily_prices_for_52w_high=daily_close if use_52w_high_filter else None,
                    max_drawdown_from_52w_high_pct=max_drawdown_from_52w_high_pct,
                    debt_ratio_series=debt_ratio_series, max_debt_ratio_pct=max_debt_ratio_pct,
                    ebitda_wide=ebitda_wide, min_ebitda_qoq_growth_pct=min_ebitda_qoq_growth_pct,
                )
            if custom_as_of_date is None and (ranked is None or ranked.empty) and len(_rank_prices.index) > 1:
                # Sparse latest period (symbols refresh independently) -- retry
                # the last few completed periods, as the old ranker page did.
                for _fb in reversed(_rank_prices.index[:-1][-3:]):
                    _cand = compute_momentum_ranking(
                        _rank_prices, membership, _fb, lookback_months, skip_months, min_price,
                        allowed_symbols,
                        max_volatility_pct=max_volatility_pct, use_risk_adjusted=use_risk_adjusted,
                        max_trailing_return_pct=max_trailing_return_pct,
                        daily_prices_for_52w_high=daily_close if use_52w_high_filter else None,
                        max_drawdown_from_52w_high_pct=max_drawdown_from_52w_high_pct,
                        debt_ratio_series=debt_ratio_series, max_debt_ratio_pct=max_debt_ratio_pct,
                    ebitda_wide=ebitda_wide, min_ebitda_qoq_growth_pct=min_ebitda_qoq_growth_pct,
                    )
                    if _cand is not None and not _cand.empty:
                        as_of_date, ranked, _fell_back = _fb, _cand, True
                        break
            if ranked is None or ranked.empty:
                st.warning("Not enough price history to compute a ranking with these parameters.")
            else:
                _universe_df = cached_load_current_universe()
                name_by_symbol = dict(zip(_universe_df["Symbol"], _universe_df["Company Name"]))
                industry_by_symbol = (
                    dict(zip(_universe_df["Symbol"], _universe_df["Industry"]))
                    if "Industry" in _universe_df.columns else {}
                )
                if is_non_india:
                    _udf = cached_load_universe_df(universe_label)
                    if "Company Name" in _udf.columns:
                        name_by_symbol = dict(zip(_udf["Symbol"], _udf["Company Name"]))
                    _sector_col = next((c for c in _udf.columns if "Sector" in c), None)
                    if _sector_col is not None:
                        industry_by_symbol = dict(zip(_udf["Symbol"], _udf[_sector_col]))

                score_col = "RiskAdjustedScore" if use_risk_adjusted else "TrailingReturn"
                table = ranked.to_frame(score_col).reset_index()
                table.columns = ["Symbol", score_col]
                table.insert(0, "Rank", range(1, len(table) + 1))
                table["Company Name"] = table["Symbol"].map(name_by_symbol).fillna("-")
                table["Industry"] = table["Symbol"].map(industry_by_symbol).fillna("-")
                table["LastPrice"] = table["Symbol"].map(_rank_prices.loc[as_of_date])
                _price_col = f"LastPrice ({_ccy})"
                table = table.rename(columns={"LastPrice": _price_col})
                _vol = compute_trailing_volatility(
                    _rank_prices, as_of_date, lookback_months, skip_months)
                table["Volatility"] = table["Symbol"].map(_vol) if _vol is not None else None
                # Fundamentals columns (display even when the screens are off;
                # missing values show as "n/a" -- banks often report no
                # EBITDA row, and names without balance-sheet data are exempt).
                _eb_disp = ebitda_wide
                if _eb_disp is None and not is_us_universe(universe_label):
                    _ew_full = cached_load_ebitda_wide()
                    if not _ew_full.empty:
                        if is_merged_universe(universe_label):
                            _eb_disp = _ew_full
                        elif is_ca_universe(universe_label):
                            _eb_disp = _ew_full[[c for c in _ew_full.columns if c.startswith("CA_")]].rename(
                                columns=lambda c: c[3:])
                        else:
                            _eb_disp = _ew_full[[c for c in _ew_full.columns if c.startswith("IN_")]].rename(
                                columns=lambda c: c[3:])
                _eb_growth = (ebitda_qoq_growth(_eb_disp, as_of_date, _rank_prices.columns)
                              if _eb_disp is not None and not _eb_disp.empty else None)
                table["EBITDA QoQ %"] = (table["Symbol"].map(_eb_growth)
                                         if _eb_growth is not None else None)
                _debt_disp = debt_ratio_series
                if _debt_disp is None and not is_us_universe(universe_label):
                    if is_merged_universe(universe_label):
                        _ca_d = cached_load_ca_debt_ratios(debt_metric)
                        _ca_d.index = [f"CA_{s}" for s in _ca_d.index]
                        _in_d = cached_load_in_debt_ratios(debt_metric)
                        _in_d.index = [f"IN_{s}" for s in _in_d.index]
                        _debt_disp = pd.concat([_ca_d, _in_d])
                    elif is_ca_universe(universe_label):
                        _debt_disp = cached_load_ca_debt_ratios(debt_metric)
                    else:
                        _debt_disp = cached_load_in_debt_ratios(debt_metric)
                table["Debt/Equity %"] = (table["Symbol"].map(_debt_disp)
                                          if _debt_disp is not None and len(_debt_disp) else None)

                def _zone(r: int) -> str:
                    if r <= top_n:
                        return "BUY"
                    if r <= exit_rank_input:
                        return "HOLD"
                    return "SELL"

                table["Zone"] = table["Rank"].apply(_zone)
                n_buy = int((table["Zone"] == "BUY").sum())
                n_hold = int((table["Zone"] == "HOLD").sum())
                _past_rank = trade_trading_dates[trade_trading_dates <= as_of_date]
                _actual_rank = _past_rank.max() if len(_past_rank) else as_of_date
                _asof_text = (
                    f"Ranking as of {_actual_rank.date()} ({_actual_rank.day_name()}; "
                    f"week ending {as_of_date.date()} {as_of_date.day_name()})"
                    if is_weekly else f"Ranking as of {_actual_rank.date()}"
                )
                st.markdown(
                    f"**{_asof_text}**  |  **{n_buy}** BUY (1–{top_n})  |  "
                    f"**{n_hold}** HOLD ({top_n + 1}–{exit_rank_input})  |  "
                    f"**{len(table)}** ranked"
                )
                if _fell_back:
                    st.caption("Latest period was sparse -- fell back to the most recent complete one with data.")
                st.caption("EBITDA QoQ % is the latest reported quarter vs prior (45-day filing lag); "
                           "Debt/Equity % is the latest-annual snapshot. “n/a” = not reported "
                           "(e.g. most banks have no EBITDA row) — those names are exempt from "
                           "the corresponding screen.")
                if custom_as_of_date is not None:
                    st.info("Historical ranking: prices/scores as of the date above, but company "
                            "name and industry are from the current constituent list.")

                def _highlight_zone(row: pd.Series) -> list:
                    if row["Zone"] == "BUY":
                        return ["background-color: rgba(46, 160, 67, 0.25)"] * len(row)
                    if row["Zone"] == "HOLD":
                        return ["background-color: rgba(210, 153, 34, 0.2)"] * len(row)
                    return [""] * len(row)

                _score_fmt = "{:.2f}" if use_risk_adjusted else "{:.2%}"
                st.dataframe(
                    table[["Rank", "Symbol", "Company Name", "Industry", score_col,
                           "Volatility", "EBITDA QoQ %", "Debt/Equity %", _price_col, "Zone"]]
                    .style.apply(_highlight_zone, axis=1)
                    .format({score_col: _score_fmt, "Volatility": "{:.2%}", _price_col: "{:.2f}",
                             "EBITDA QoQ %": "{:.1f}%", "Debt/Equity %": "{:.0f}%"},
                            na_rep="n/a"),
                    hide_index=True, height=560, width="stretch",
                )
                _dl_table = table.copy()
                _dl_table[["EBITDA QoQ %", "Debt/Equity %"]] = (
                    _dl_table[["EBITDA QoQ %", "Debt/Equity %"]].fillna("n/a"))
                st.download_button(
                    "Download full ranking as CSV",
                    _dl_table.to_csv(index=False).encode("utf-8"),
                    file_name=f"{UNIVERSES.get(universe_label, 'all')}_ranking_{as_of_date.date()}.csv",
                    mime="text/csv",
                )
    st.subheader("Current holdings")
    # Connected broker? Then this shows what is ACTUALLY in the broker
    # account (live qty/cost/value), not the backtest target. The target
    # table below is the fallback when no broker is connected (US
    # universes never connect), and after a fetch failure.
    _broker_holdings, _broker_label, _broker_err = _connected_broker_holdings(universe_label)
    # --- Broker connection / account sync (moved here from Broker Holdings) --
    # Connected: SnapTrade account selector + Refresh + Disconnect. Not
    # connected: the same connect forms the Broker Holdings page uses
    # (Kotak credentials form / SnapTrade Save & Connect), so live holdings
    # can be synced right here without leaving the Backtest page. The
    # Broker Holdings page and the Place-orders dialogs share the same
    # session_state clients and saved creds, so connecting in any of them
    # counts here.
    if not is_us_universe(universe_label) and not is_merged_universe(universe_label):
        _port_is_ca = is_ca_universe(universe_label)
        _port_client_key = "snap_client" if _port_is_ca else "kotak_client"
        _port_client = st.session_state.get(_port_client_key)
        if _port_client is not None:
            _pc1, _pc2, _pc3 = st.columns([2, 1, 1])
            with _pc1:
                if _port_is_ca:
                    try:
                        _port_accounts = _port_client.get_accounts()
                    except Exception as _pae:
                        _port_accounts = []
                        st.caption(f"Could not list accounts: {_pae}")
                    if _port_accounts:
                        _port_labels: dict[str, str] = {}
                        for _pa in _port_accounts:
                            _pl = _port_client.account_label(_pa)
                            _pb, _pn = _pl, 2
                            while _pl in _port_labels:
                                _pl = f"{_pb} ({_pn})"
                                _pn += 1
                            _port_labels[_pl] = str(_pa.get("id"))
                        _port_cur = next(
                            (k for k, v in _port_labels.items()
                             if v == str(_port_client._resolve_account_id())),
                            list(_port_labels)[0])
                        _port_picked = st.selectbox(
                            "Broker account", list(_port_labels),
                            index=list(_port_labels).index(_port_cur),
                            key="port_snap_account_select")
                        if _port_labels[_port_picked] != str(_port_client._resolve_account_id()):
                            _port_client.account_id = _port_labels[_port_picked]
                            try:
                                _port_client._accounts_cache = None
                            except Exception:
                                pass
                            try:
                                from brokers.snaptrade import load_creds_cache as _port_snap_load2
                                from brokers.snaptrade import save_creds_cache as _port_snap_save
                                _merged = {**_port_snap_load2(),
                                           **(st.session_state.get("snap_creds") or {}),
                                           "ST_ACCOUNT_ID": _port_client.account_id}
                                st.session_state["snap_creds"] = _merged
                                _port_snap_save(_merged)
                            except Exception:
                                pass
                            st.session_state.pop("snap_preview", None)
                            st.session_state.pop("current_holdings_broker_cache", None)
                            st.rerun()
                    else:
                        st.caption("Connected, but no brokerage account is linked yet — "
                                   "link Wealthsimple via the SnapTrade portal/dashboard "
                                   "(Place orders dialog), then Refresh.")
                else:
                    st.caption("**Kotak Neo** demat account")
            with _pc2:
                if st.button("🔄 Sync holdings", key="refresh_broker_holdings_btn",
                             width="stretch",
                             help="Re-fetch live holdings from the broker now "
                                  "(otherwise refreshed at most every 60s)."):
                    st.session_state.pop("current_holdings_broker_cache", None)
                    st.rerun()
            with _pc3:
                if st.button("Disconnect", key="port_disconnect_btn", width="stretch"):
                    try:
                        _port_client.logout()
                    except Exception:
                        pass
                    st.session_state.pop(_port_client_key, None)
                    st.session_state.pop("current_holdings_broker_cache", None)
                    st.session_state.pop("snap_preview", None)
                    st.session_state.pop("kotak_preview", None)
                    st.rerun()
        else:
            with st.container(border=True):
                st.markdown("**Connect broker — sync live holdings & account**")
                if st.session_state.get("port_broker_auth_error"):
                    st.error(st.session_state.pop("port_broker_auth_error"))
                if _port_is_ca:
                    from brokers.snaptrade import DASHBOARD_URL as _PORT_DASH_URL
                    from brokers.snaptrade import load_creds_cache as _port_snap_load
                    from brokers.snaptrade import save_creds_cache as _port_snap_save2
                    _port_disk = _port_snap_load()
                    _port_mode_def = ("Commercial API Key"
                                      if str(_port_disk.get("ST_MODE") or "").lower() == "commercial"
                                      else "Personal API Key")
                    st.session_state.setdefault("port_snap_mode_input", _port_mode_def)
                    _port_mode = st.selectbox(
                        "SnapTrade auth mode", ["Personal API Key", "Commercial API Key"],
                        key="port_snap_mode_input")
                    _port_comm = _port_mode.startswith("Commercial")
                    _port_cid = st.text_input(
                        "Client ID", value=str(_port_disk.get("ST_CLIENT_ID") or ""),
                        key="port_snap_client_id")
                    _port_ckey = st.text_input(
                        "Consumer Key", value=str(_port_disk.get("ST_CONSUMER_KEY") or ""),
                        type="password", key="port_snap_consumer_key")
                    _port_uid = _port_usecret = None
                    if _port_comm:
                        _port_uid = st.text_input(
                            "SnapTrade User ID",
                            value=str(_port_disk.get("ST_USER_ID") or "trador-canada"),
                            key="port_snap_user_id")
                        _port_usecret = st.text_input(
                            "User Secret",
                            value=str(_port_disk.get("ST_USER_SECRET") or ""),
                            type="password", key="port_snap_user_secret")
                    _port_acct = st.text_input(
                        "Account ID (optional)",
                        value=str(_port_disk.get("ST_ACCOUNT_ID") or ""),
                        key="port_snap_account_id")

                    def _port_collect_snap() -> dict:
                        return {"ST_MODE": "commercial" if _port_comm else "personal",
                                "ST_CLIENT_ID": _port_cid.strip(),
                                "ST_CONSUMER_KEY": _port_ckey,
                                "ST_USER_ID": (_port_uid or "").strip(),
                                "ST_USER_SECRET": (_port_usecret or ""),
                                "ST_ACCOUNT_ID": _port_acct.strip()}

                    _pb1, _pb2, _pb3 = st.columns(3)
                    with _pb1:
                        if st.button("Save & Connect to SnapTrade",
                                     key="port_snap_save_btn", width="stretch"):
                            _entered = _port_collect_snap()
                            st.session_state["snap_creds"] = _entered
                            _port_snap_save2(_entered)
                            try:
                                _c = get_broker(
                                    "snaptrade", client_id=_entered["ST_CLIENT_ID"],
                                    consumer_key=_entered["ST_CONSUMER_KEY"],
                                    user_id=_entered["ST_USER_ID"] or None,
                                    user_secret=_entered["ST_USER_SECRET"] or None,
                                    account_id=_entered["ST_ACCOUNT_ID"] or None,
                                    mode=_entered["ST_MODE"])
                                _c.connect()
                                st.session_state["snap_client"] = _c
                                st.session_state.pop("snap_preview", None)
                                st.session_state.pop("current_holdings_broker_cache", None)
                                if not _c.get_accounts():
                                    st.session_state["port_broker_auth_error"] = (
                                        "Connected to SnapTrade, but no brokerage account is "
                                        "linked yet — connect Wealthsimple via the "
                                        "portal/dashboard, then Sync holdings.")
                                st.rerun()
                            except Exception as _ce:
                                st.session_state["port_broker_auth_error"] = f"Connect failed: {_ce}"
                                st.rerun()
                    with _pb2:
                        if _port_comm and st.button(
                                "Register SnapTrade user", key="port_snap_register_btn",
                                width="stretch"):
                            _entered = _port_collect_snap()
                            _port_snap_save2(_entered)
                            try:
                                _c = get_broker(
                                    "snaptrade", client_id=_entered["ST_CLIENT_ID"],
                                    consumer_key=_entered["ST_CONSUMER_KEY"],
                                    mode="commercial")
                                _secret = _c.register_user(
                                    _entered["ST_USER_ID"] or "trador-canada")
                                st.session_state["port_snap_user_secret"] = _secret
                                _port_snap_save2({**_entered, "ST_USER_SECRET": _secret,
                                                  "ST_USER_ID": _c.user_id})
                                st.success("SnapTrade user registered — secret saved. "
                                           "Now open the portal and connect Wealthsimple.")
                            except Exception as _re:
                                st.error(f"Register failed: {_re}")
                    with _pb3:
                        if st.button("Connect Wealthsimple (portal)",
                                     key="port_snap_portal_btn", width="stretch"):
                            if _port_comm:
                                _entered = _port_collect_snap()
                                try:
                                    _c = get_broker(
                                        "snaptrade", client_id=_entered["ST_CLIENT_ID"],
                                        consumer_key=_entered["ST_CONSUMER_KEY"],
                                        user_id=_entered["ST_USER_ID"] or None,
                                        user_secret=_entered["ST_USER_SECRET"] or None,
                                        mode="commercial")
                                    st.link_button(
                                        "Open SnapTrade Connection Portal (5 min)",
                                        _c.login_portal_url(), key="port_snap_portal_link",
                                        width="stretch")
                                except Exception as _pe:
                                    st.error(f"Portal link failed: {_pe}")
                            else:
                                st.link_button("Open SnapTrade Dashboard", _PORT_DASH_URL,
                                               key="port_snap_dash_link", width="stretch")
                    st.caption("Personal mode: connect Wealthsimple in the SnapTrade "
                               "dashboard first, then Save & Connect. The account "
                               "selector above appears once connected.")
                else:
                    from brokers.kotak_neo import load_creds_cache as _port_k_load
                    _port_kdisk = _port_k_load()
                    _port_ksaved = {**_port_kdisk,
                                    **(st.session_state.get("kotak_creds") or {})}

                    def _port_kprefill(k):
                        return str(_port_ksaved.get(k) or "")

                    with st.form("port_kotak_connect_form"):
                        _pk1, _pk2 = st.columns(2)
                        with _pk1:
                            _pconsumer = st.text_input(
                                "Consumer key (access token)", type="password",
                                key="port_kotak_consumer_key",
                                value=_port_kprefill("NEO_CONSUMER_KEY"))
                            _pmpin = st.text_input(
                                "MPIN (6-digit trading PIN)", type="password",
                                key="port_kotak_mpin",
                                value=_port_kprefill("NEO_MPIN"))
                        with _pk2:
                            _pucc = st.text_input(
                                "UCC / client code", key="port_kotak_ucc",
                                value=_port_kprefill("NEO_UCC"))
                            _pmobile = st.text_input(
                                "Registered mobile (+91...)", key="port_kotak_mobile",
                                value=_port_kprefill("NEO_MOBILE_NUMBER"))
                        _ptotp = st.text_input(
                            "TOTP secret seed", type="password", key="port_kotak_totp_seed",
                            value=_port_kprefill("NEO_TOTP_SEED"),
                            help="The Authenticator SETUP key (not the rotating 6-digit code).")
                        _psubmitted = st.form_submit_button(
                            "Connect to Kotak Neo", width="stretch")
                    if _psubmitted:
                        from brokers.kotak_neo import save_creds_cache as _port_k_save
                        _entered = {"NEO_CONSUMER_KEY": _pconsumer.strip(),
                                    "NEO_MOBILE_NUMBER": _pmobile.strip(),
                                    "NEO_UCC": _pucc.strip(),
                                    "NEO_TOTP_SEED": _ptotp.strip(),
                                    "NEO_MPIN": _pmpin.strip()}
                        st.session_state["kotak_creds"] = _entered
                        _port_k_save(_entered)
                        try:
                            _c = get_broker(
                                "kotak_neo", consumer_key=_entered["NEO_CONSUMER_KEY"],
                                mobile=_entered["NEO_MOBILE_NUMBER"],
                                ucc=_entered["NEO_UCC"], mpin=_entered["NEO_MPIN"],
                                totp_seed=_entered["NEO_TOTP_SEED"])
                            _c.connect()
                            st.session_state["kotak_client"] = _c
                            st.session_state.pop("kotak_preview", None)
                            st.session_state.pop("current_holdings_broker_cache", None)
                        except Exception as _ke:
                            st.session_state["port_broker_auth_error"] = f"Connect failed: {_ke}"
                        st.rerun()
                    st.caption("Credentials are saved on this host only (0600, "
                               "gitignored), same store as Place orders. This host's "
                               "public IP must be whitelisted in Kotak Neo.")
    _showed_broker = False
    if _broker_holdings:
        _target_set = set(last_holdings)
        _brows = []
        for _sym, _h in _broker_holdings.items():
            _px = _h.close_price if _h.close_price else None
            # Exact units (incl. fractional) for valuation so the total
            # matches the broker; whole-share qty understates by every
            # fractional remainder (SnapTrade/Wealthsimple).
            _uq = _h.units if getattr(_h, "units", None) is not None else _h.qty
            _mv = (_px * _uq) if _px else None
            _r = rank_info.get(str(_sym), {})
            _brows.append({
                "Symbol": _sym,
                "Qty": _uq,
                "Avg cost": _h.avg_price,
                "Last price": _px,
                "Market value": _mv,
                "P&L vs avg": ((_mv - _h.avg_price * _uq)
                               if (_mv is not None and _h.avg_price) else None),
                "Rank": _r.get("rank"),
                "Zone": _r.get("zone", ""),
                "In target": "Yes" if _sym in _target_set else "",
                "Do not trade": "Yes" if getattr(_h, "do_not_trade", False) else "",
                "_sort_rank": _r.get("rank") if _r.get("rank") is not None else 10 ** 9,
            })
        _bdf = pd.DataFrame(_brows).sort_values(["_sort_rank", "Symbol"]).drop(columns="_sort_rank")
        _btotal = float(_bdf["Market value"].sum(skipna=True))
        _bdf["Weight %"] = (_bdf["Market value"] / _btotal * 100) if _btotal > 0 else 0.0
        _bdf = _bdf[["Symbol", "Qty", "Avg cost", "Last price", "Market value",
                     "P&L vs avg", "Weight %", "Rank", "Zone", "In target", "Do not trade"]]
        _bpnl = _bdf["P&L vs avg"].sum(skipna=True)
        _bunpriced = int(_bdf["Market value"].isna().sum())
        _tm1, _tm2, _tm3 = st.columns(3)
        _tm1.metric("Total value (holdings)", f"{_ccy} {_btotal:,.0f}")
        _tm2.metric("Positions", f"{len(_bdf)}")
        _tm3.metric("P&L vs avg cost",
                    f"{_ccy} {_bpnl:,.0f}" if pd.notna(_bpnl) else "—")
        st.caption(
            f"Live holdings in **{_broker_label}** (actual broker positions, refreshed "
            f"at most every 60s; Last price is the broker-reported price in the "
            f"holdings payload) · "
            f"{int((_bdf['In target'] == 'Yes').sum())} of {len(_bdf)} are in the "
            "current strategy target. Rank/Zone from the backtest's last ranking. "
            "Tag do-not-trade names in Place orders or the Broker Holdings page."
            + (f" {_bunpriced} position(s) have no broker price and are excluded "
               "from the total." if _bunpriced else "")
        )
        st.dataframe(
            _bdf.style.format({
                "Avg cost": f"{_ccy} {{:,.2f}}", "Last price": f"{_ccy} {{:,.2f}}",
                "Market value": f"{_ccy} {{:,.0f}}", "P&L vs avg": f"{_ccy} {{:,.0f}}",
                "Weight %": "{:.2f}%",
                "Qty": lambda v: ("" if pd.isna(v) else
                                  f"{float(v):,.4f}".rstrip("0").rstrip(".")),
                "Rank": lambda v: "" if pd.isna(v) else f"{int(v)}",
            }, na_rep="—"),
            hide_index=True, height=340, width="stretch",
        )
        _showed_broker = True
    elif _broker_err:
        st.warning(_broker_err)
    elif _broker_holdings is not None and not _broker_holdings:
        st.info(f"Connected to {_broker_label}, but that account currently holds no positions.")
    if not _showed_broker:
        if complete_holdings:
            # Same completed-rebalance set as the All Trades log above (defined
            # there): holdings after the last completed rebalance, dated by the
            # actual last trading day of that period -- not the future-dated
            # in-progress period's intended holdings. This IS the target set
            # passed to the order dialog below.
            _past = trade_trading_dates[trade_trading_dates <= last_date]
            actual_last = _past.max() if len(_past) else last_date
            if last_holdings == ["GOLD"]:
                st.caption(f"As of {actual_last.date()} (last completed rebalance)")
                st.info("Currently in the **gold defensive regime** -- 100% GOLDBEES, no individual stocks held.")
            else:
                # Weekly: show both the actual last trading day the prices
                # printed on AND the Friday period-end label it belongs to
                # (e.g. data ending Wed Dec-09 sits in the week ending Fri
                # Dec-11) -- otherwise "As of <Wed>" looks like a midweek
                # rebalance that never happened.
                _asof = (f"As of {actual_last.date()} ({actual_last.day_name()}; "
                         f"week ending {last_date.date()} {last_date.day_name()})"
                         if is_weekly else f"As of {actual_last.date()}")
                if (_broker_holdings is None and not is_us_universe(universe_label)
                        and not is_merged_universe(universe_label)):
                    st.caption("Not connected to a broker — showing the strategy target. "
                               "Use the connect / account controls above (or **Place "
                               "orders**) to sync live broker holdings into this section.")
                st.caption(f"{_asof} ({len(last_holdings)} stocks, equal-weighted, after last completed rebalance) "
                           "— this is the target set used by Place orders; Rank/Zone come from the backtest's "
                           "own last rebalance ranking (no extra ranking run).")
                _hold_rows = []
                for _s in last_holdings:
                    _r = rank_info.get(_s, {})
                    _hold_rows.append({
                        "Symbol": _s,
                        "Rank": _r.get("rank", ""),
                        "Zone": _r.get("zone", ""),
                    })
                st.dataframe(pd.DataFrame(_hold_rows), hide_index=True, height=300)
                st.caption("Target set above is what **Place orders** (top of page) uses. "
                           "Rank/Zone come from the backtest's own last rebalance.")
        else:
            st.caption("No rebalance has occurred yet with these parameters.")
    if st.session_state.get("broker_exec_results"):
        with st.expander("Last broker execution results"):
            st.dataframe(pd.DataFrame(st.session_state["broker_exec_results"]), hide_index=True, width="stretch")

with tab_data:
    st.subheader("Data coverage")
    st.write(f"**Stocks loaded:** {monthly_prices.shape[1]}")
    # End date is the actual last trading day in the daily data, not the
    # final resample label (which can be a weekend/holiday month-end).
    _last_td = trade_trading_dates.max()
    st.write(f"**Date range:** {monthly_prices.index.min().date()} to {_last_td.date()} ({_last_td.day_name()}; last trading day in data)")
    # Refresh lives with the other strategy actions above the tabs.
    if membership is not None:
        avg_eligible = membership.sum(axis=1).replace(0, np.nan).mean()
        st.write(f"**Avg. eligible stocks/{period_word} (point-in-time):** {avg_eligible:.0f}")
    st.write(f"**Rebalances:** {len(complete_holdings)}")

    st.divider()
    st.caption(
        "Point-in-time membership calendar is best-effort: authoritative (NSE-published) for "
        "1998-2020, approximated from periodic snapshot diffs for 2020-2026. ~25% of historical "
        "constituent names could not be resolved to a live ticker -- those are almost entirely "
        "companies that were delisted, merged, or liquidated, with no tradable price series "
        "available anywhere. See build_membership_calendar.py for details."
    )
