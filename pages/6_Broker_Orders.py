"""
Broker Orders page: generate the momentum strategy's market order list
and (for a live broker, from a static-IP-whitelisted host only) execute it.

Brokers (see brokers/ package): "manual" (offline: holdings CSV upload,
local-close pricing, never sends orders -- the safe default, and the only
mode available on the public Streamlit Cloud deployment) and "kotak_neo"
(live Kotak Securities TradeAPI: preview against real holdings/limits,
execution behind an explicit confirmation -- SEBI requires API orders to
originate from a broker-whitelisted static IP, so this only works when
Streamlit itself runs on that host, e.g. your own machine).

Credentials (kotak_neo): NEO_CONSUMER_KEY / NEO_MOBILE_NUMBER / NEO_UCC /
NEO_MPIN / NEO_TOTP_SEED env vars (or a [kotak_neo] section in a LOCAL
.streamlit/secrets.toml). Never enter credentials anywhere hosted publicly.
"""
import pandas as pd
import streamlit as st

from backtest_engine import (
    UNIVERSES,
    currency_for_universe,
    default_min_price_for_universe,
    load_wide_daily_field,
    stocks_dir_for_universe,
)
from brokers import BROKERS, get_broker
from brokers.base import OrderRequest
from momentum_strategy import compute_holdings_history
from order_list_engine import build_order_list
from streamlit_cache import _save_universe_choice, sync_universe_widget

_universe_for_title = st.session_state.get("universe_select", "Nifty 500")
if _universe_for_title not in UNIVERSES:
    _universe_for_title = "Nifty 500"
st.set_page_config(page_title=f"{_universe_for_title} Broker Orders", layout="wide")
st.title(f"{_universe_for_title} Broker Orders")
st.caption(
    "Diffs the strategy's target holdings (after the last completed rebalance) against your "
    "actual holdings and sizes market orders (CNC) to move between them. Preview first; "
    "execution (Kotak only) sends real orders from THIS machine -- SEBI requires API orders "
    "from a broker-whitelisted static IP, so this page can only execute on a local/private "
    "deployment, never on Streamlit Cloud."
)

with st.sidebar:
    st.header("Broker")
    broker_name = st.selectbox(
        "Broker", ["manual", "kotak_neo"], index=0,
        help="manual = offline (holdings CSV + local closes, never sends). "
             "kotak_neo = live Kotak Securities TradeAPI (NEO_* env credentials; "
             "static-IP host required for execution)."
    )
    is_live = broker_name == "kotak_neo"

    st.header("Universe")
    universe_options = list(UNIVERSES.keys())
    sync_universe_widget("broker_universe", universe_options)
    universe_label = st.selectbox(
        "Universe", universe_options, index=universe_options.index("Nifty 500"), key="broker_universe",
        on_change=_save_universe_choice, args=("broker_universe",),
    )
    _ccy = currency_for_universe(universe_label)

    st.header("Strategy / sizing")
    capital = st.number_input(f"Capital ({_ccy})", min_value=1000.0, value=1_000_000.0, step=100_000.0)
    n_stocks = st.slider("Number of stocks held", min_value=5, max_value=100, value=10, step=5)
    lookback = st.slider("Trailing return lookback (months)", min_value=1, max_value=24, value=10, step=1)
    skip = st.slider("Skip period (months)", min_value=0, max_value=3, value=1, step=1)
    min_price = st.number_input(
        f"Minimum price filter ({_ccy})", min_value=0.0,
        value=default_min_price_for_universe(universe_label), step=5.0,
    )

    holdings_upload = None
    if not is_live:
        holdings_upload = st.file_uploader(
            "Current holdings CSV (optional; Symbol,Qty[,AvgPrice])", type="csv",
            help="Export from your broker app, or leave empty to generate a from-flat buy list."
        )

    # --- Kotak connection (session-only; credentials stay in env/secrets) ---
    kotak_client = st.session_state.get("kotak_client")
    if is_live:
        st.header("Kotak Neo connection")
        if kotak_client is None:
            st.caption(
                "Requires NEO_CONSUMER_KEY, NEO_MOBILE_NUMBER, NEO_UCC, NEO_MPIN, "
                "NEO_TOTP_SEED in the server environment (or [kotak_neo] in a local "
                "secrets.toml) and this host's public IP whitelisted by Kotak."
            )
            if st.button("Connect to Kotak Neo"):
                try:
                    client = get_broker("kotak_neo")
                    # Local secrets.toml fallback (never committed -- see .gitignore)
                    try:
                        _attr = {"NEO_CONSUMER_KEY": "consumer_key", "NEO_MOBILE_NUMBER": "mobile",
                                 "NEO_UCC": "ucc", "NEO_MPIN": "mpin", "NEO_TOTP_SEED": "totp_seed"}
                        for env_key, attr in _attr.items():
                            if env_key in st.secrets.get("kotak_neo", {}):
                                setattr(client, attr, st.secrets["kotak_neo"][env_key])
                    except Exception:
                        pass
                    client.connect()
                    st.session_state["kotak_client"] = client
                    st.success("Connected (session valid for today; it cannot be reused tomorrow).")
                    st.rerun()
                except Exception as e:
                    st.error(f"Connect failed: {e}")
        else:
            st.success("Connected to Kotak Neo.")
            if st.button("Disconnect / logout"):
                try:
                    kotak_client.logout()
                except Exception:
                    pass
                st.session_state.pop("kotak_client", None)
                st.session_state.pop("broker_preview", None)
                st.rerun()


def _target_holdings() -> tuple[pd.Timestamp, list[str]]:
    params = dict(
        universe=universe_label, rebal_freq="Monthly",
        lookback_months=lookback, skip_months=skip, hold_months=1,
        n_stocks=n_stocks, min_price=min_price, price_col="Adj Close",
        use_membership_filter=True, weighting_mode="equal_monthly",
        use_exit_band=False, exit_band_pct=0.0, use_regime_filter=False,
        gold_entry_lookback=150, gold_exit_lookback=55,
        max_volatility_pct=None, use_risk_adjusted=False, max_trailing_return_pct=500.0,
        max_drawdown_from_52w_high_pct=None,
        max_debt_ratio_pct=20.0 if universe_label == "Canada 500" else None,
        debt_metric="Debt / Equity",
    )
    history = compute_holdings_history(params)
    if not history:
        raise RuntimeError("no holdings computed -- not enough eligible data for these parameters")
    asof, target = history[-1]
    if target == ["GOLD"]:
        raise RuntimeError("strategy is in the gold defensive regime -- no stock orders to generate")
    return asof, target


# --- Preview generation -------------------------------------------------------
if is_live and kotak_client is None:
    st.info("Connect to Kotak Neo (sidebar) to generate a live-holdings preview. "
            "Use the manual broker for an offline list.")
elif st.button("Generate / refresh order preview"):
    try:
        asof, target = _target_holdings()
        close_wide = load_wide_daily_field("Close", stocks_dir_for_universe(universe_label))
        local_quotes = close_wide.ffill().iloc[-1].dropna().to_dict()

        if is_live:
            broker = kotak_client
        else:
            broker = get_broker("manual", holdings_csv=holdings_upload,
                                quotes={k: float(v) for k, v in local_quotes.items()})
            broker.connect()
        current = {s: h.qty for s, h in broker.get_holdings().items()}
        all_syms = sorted(set(target) | set(current))
        live_quotes = broker.get_quotes(all_syms) if is_live else {}
        prices = {s: float(live_quotes.get(s) or local_quotes.get(s)) for s in all_syms
                  if (live_quotes.get(s) or local_quotes.get(s))}
        orders = build_order_list(target, current, prices, capital)
        limits = broker.get_limits() if is_live else None
        st.session_state["broker_preview"] = {
            "broker": broker_name, "asof": asof, "target": target,
            "current": current, "orders": orders,
            "cash": getattr(limits, "available_cash", None) if limits else None,
        }
        if not is_live:
            broker.logout()
        st.success(f"Preview generated against {broker_name} holdings.")
    except Exception as e:
        st.error(str(e))

preview = st.session_state.get("broker_preview")
if preview is not None:
    orders: pd.DataFrame = preview["orders"]
    st.divider()
    st.subheader(f"Order preview — {preview['broker']} (target as of {preview['asof'].date()})")
    cols = st.columns(4)
    cols[0].metric("Target names", len(preview["target"]))
    cols[1].metric("Current positions", len(preview["current"]))
    if preview.get("cash") is not None:
        cols[2].metric("Available cash (limits)", f"{_ccy} {preview['cash']:,.0f}")
    buy_v = orders.loc[orders["side"] == "BUY", "est_value"].sum() if len(orders) else 0.0
    sell_v = orders.loc[orders["side"] == "SELL", "est_value"].sum() if len(orders) else 0.0
    cols[3].metric("Net cash needed", f"{_ccy} {buy_v - sell_v:,.0f}",
                   delta=f"buys {_ccy} {buy_v:,.0f} / sells {_ccy} {sell_v:,.0f}")
    st.caption(f"Target: {', '.join(preview['target'])}")
    if len(orders):
        st.dataframe(orders, hide_index=True, width="stretch")
        st.download_button(
            "Download order list (CSV)",
            orders.to_csv(index=False).encode("utf-8"),
            file_name=f"order_list_{preview['asof'].date()}.csv", mime="text/csv",
        )
    else:
        st.success("Portfolio already matches the target — no orders needed.")

    # --- Execution (live broker only, guarded) --------------------------------
    st.divider()
    st.subheader("Execute")
    if not is_live:
        st.info("Manual broker never sends orders. Download the list and place it in your "
                "broker app, or switch to kotak_neo on a static-IP host to execute here.")
    elif preview["broker"] != "kotak_neo":
        st.warning("This preview was generated for a different broker. Regenerate it after connecting to Kotak Neo.")
    else:
        confirm = st.checkbox(
            "I confirm this dashboard is running on my Kotak-whitelisted static-IP host, "
            "the preview above is correct, and I want to place these MARKET orders now."
        )
        if st.button("🚀 Execute market orders", disabled=not confirm or len(orders) == 0):
            results = []
            for r in orders.itertuples():
                res = kotak_client.place_market_order(OrderRequest(
                    symbol=r.symbol, side=r.side, qty=int(r.qty),
                    tag=f"nifty500-{preview['asof'].date()}"))
                results.append({
                    "symbol": r.symbol, "side": r.side, "qty": int(r.qty),
                    "ok": res.ok, "order_id": res.order_id or "", "message": res.message,
                })
                st.write(f"{r.side} {r.symbol} x{int(r.qty)}: **{'OK' if res.ok else 'FAILED'}** "
                         f"{res.order_id or ''} {res.message}")
            st.session_state["broker_exec_results"] = results
            st.warning("Execution done (each order attempted exactly once). Reconcile fills in the "
                       "Kotak order book — failed/ambiguous orders are NOT retried automatically.")

if st.session_state.get("broker_exec_results"):
    with st.expander("Last execution results"):
        st.dataframe(pd.DataFrame(st.session_state["broker_exec_results"]), hide_index=True, width="stretch")
