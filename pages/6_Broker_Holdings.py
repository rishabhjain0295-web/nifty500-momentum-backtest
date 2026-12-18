"""
Broker Holdings: live holdings from the connected broker for the selected
universe -- Kotak Neo for Indian universes, Wealthsimple for Canada
(TSX Composite + CAD-hedged CDRs). Read-only view (order placement stays
in the Backtest page's Place-orders dialog); sessions/credentials are the
same saved ones the dialogs use, so connecting here carries over there.

Holdings can be tagged "do not trade" (shared store with the order
dialogs): tagged names are excluded from rebalance order lists entirely.
"""
import pandas as pd
import streamlit as st

from backtest_engine import UNIVERSES, currency_for_universe, is_ca_universe, is_us_universe
from brokers import get_broker
from streamlit_cache import sync_universe_widget

st.set_page_config(page_title="Broker Holdings", layout="wide")
st.title("Broker Holdings")
st.caption(
    "Live holdings from your connected broker for the selected universe — "
    "Kotak Neo (India) or Wealthsimple (Canada). Read-only here; placing "
    "orders stays in the Backtest page's Place-orders dialog. Sessions and "
    "the do-not-trade tags are shared with that dialog."
)

with st.sidebar:
    st.header("Universe")
    universe_options = list(UNIVERSES.keys())
    sync_universe_widget("broker_universe", universe_options)
    universe_label = st.selectbox(
        "Universe", universe_options, index=universe_options.index("Nifty 500"), key="broker_universe",
        help="Decides which broker to connect: Indian universes use Kotak Neo, "
             "Canada 500 / US CDRs (CAD Hedged) use Wealthsimple.",
    )

if is_us_universe(universe_label):
    st.info("US universes (S&P 500 / NASDAQ-100) have no broker connection yet — "
            "use the Manual page / CSV order lists for those. Switch to an Indian "
            "universe (Kotak Neo) or Canada 500 (Wealthsimple) to view live holdings.")
    st.stop()

_is_ws = is_ca_universe(universe_label)
broker_name = "wealthsimple" if _is_ws else "kotak_neo"
broker_label = "Wealthsimple" if _is_ws else "Kotak Neo"
_ccy = currency_for_universe(universe_label)
_client_key = "ws_client" if _is_ws else "kotak_client"


def _rerun_page() -> None:
    st.rerun()


def _restore_client():
    """Adopt a saved same-day session if one exists (validated read-only);
    returns the connected client or None (form shown)."""
    if _is_ws:
        from brokers.wealthsimple import (
            DEFAULT_CLIENT_ID, WealthsimpleSessionExpiredError,
            clear_session_cache as _ws_clear, load_creds_cache as _ws_creds,
            load_session_cache as _ws_load_session,
        )
        disk = _ws_creds()
        sess = _ws_load_session(disk.get("WS_EMAIL"), disk.get("WS_CLIENT_ID") or DEFAULT_CLIENT_ID)
        if not sess:
            return None
        client = get_broker(
            "wealthsimple", email=disk.get("WS_EMAIL"), password=disk.get("WS_PASSWORD"),
            totp_seed=disk.get("WS_TOTP_SEED"), client_id=disk.get("WS_CLIENT_ID") or DEFAULT_CLIENT_ID,
            account_id=disk.get("WS_ACCOUNT_ID") or None, session=sess)
        try:
            client.connect()
            client.get_accounts()
        except WealthsimpleSessionExpiredError as e:
            _ws_clear()
            st.session_state["broker_auth_error"] = f"Saved Wealthsimple session rejected — please reconnect. {e}"
            return None
        except Exception:
            return None
        return client
    from brokers.kotak_neo import (
        KotakSessionExpiredError, clear_session_cache as _k_clear,
        load_creds_cache as _k_creds, load_session_cache as _k_load_session,
    )
    disk = _k_creds()
    sess = _k_load_session(disk.get("NEO_CONSUMER_KEY"), disk.get("NEO_UCC"), disk.get("NEO_MOBILE_NUMBER"))
    if not sess:
        return None
    client = get_broker(
        "kotak_neo", consumer_key=disk.get("NEO_CONSUMER_KEY"), mobile=disk.get("NEO_MOBILE_NUMBER"),
        ucc=disk.get("NEO_UCC"), mpin=disk.get("NEO_MPIN"), totp_seed=disk.get("NEO_TOTP_SEED"),
        session=sess)
    try:
        client.get_holdings()  # validation call
    except KotakSessionExpiredError as e:
        _k_clear()
        st.session_state["broker_auth_error"] = f"Saved Kotak session rejected — please reconnect. {e}"
        return None
    except Exception:
        return None
    return client


client = st.session_state.get(_client_key)
if client is None:
    client = _restore_client()
    if client is not None:
        st.session_state[_client_key] = client

if client is None:
    if st.session_state.get("broker_auth_error"):
        st.error(st.session_state.pop("broker_auth_error"))
    if _is_ws:
        from brokers.wealthsimple import DEFAULT_CLIENT_ID as _WS_DEF_CLIENT
        from brokers.wealthsimple import load_creds_cache as _ws_load_creds2
        _disk = _ws_load_creds2()
        _seed_prefill = str(_disk.get("WS_TOTP_SEED") or "")
        if _seed_prefill.isdigit() and len(_seed_prefill) == 6:
            _seed_prefill = ""
        with st.form("broker_ws_connect"):
            email = st.text_input("Wealthsimple email", value=str(_disk.get("WS_EMAIL") or ""))
            password = st.text_input("Password", value=str(_disk.get("WS_PASSWORD") or ""), type="password")
            totp_seed = st.text_input("TOTP secret seed (if 2FA enabled)", value=_seed_prefill, type="password",
                                      help="Authenticator SETUP key, or leave blank and use the 6-digit code below.")
            otp_code = st.text_input("2FA code now (6-digit, no seed saved)", value="", type="password",
                                     help="Paste the CURRENT Authenticator code and Connect immediately "
                                          "(expires ~30s, never saved), or leave blank and approve the "
                                          "sign-in prompt in the Wealthsimple app.")
            _c1, _c2 = st.columns(2)
            with _c1:
                ws_client_id = st.text_input("Client ID (advanced)", value=str(_disk.get("WS_CLIENT_ID") or _WS_DEF_CLIENT))
            with _c2:
                ws_account_id = st.text_input("Account ID (optional)", value=str(_disk.get("WS_ACCOUNT_ID") or ""))
            if st.form_submit_button("Connect to Wealthsimple", width="stretch"):
                from brokers.wealthsimple import save_creds_cache as _ws_save_creds
                _entered = {"WS_EMAIL": email.strip(), "WS_PASSWORD": password,
                            "WS_TOTP_SEED": totp_seed.strip(),
                            "WS_CLIENT_ID": ws_client_id.strip() or _WS_DEF_CLIENT,
                            "WS_ACCOUNT_ID": ws_account_id.strip()}
                _ws_save_creds(_entered)
                try:
                    _c = get_broker("wealthsimple", email=email.strip(), password=password,
                                    totp_seed=totp_seed.strip(), client_id=_entered["WS_CLIENT_ID"],
                                    account_id=_entered["WS_ACCOUNT_ID"] or None,
                                    otp_code=otp_code.strip() or None)
                    with st.spinner("Logging in — approve the prompt in the Wealthsimple app if asked..."):
                        _c.connect()
                    _c.get_accounts()
                    st.session_state["ws_client"] = _c
                    _rerun_page()
                except Exception as e:
                    st.session_state["broker_auth_error"] = f"Connect failed: {e}"
                    _rerun_page()
    else:
        from brokers.kotak_neo import load_creds_cache as _k_load_creds2
        _disk = _k_load_creds2()
        with st.form("broker_kotak_connect"):
            consumer_key = st.text_input("Consumer key (access token)", value=str(_disk.get("NEO_CONSUMER_KEY") or ""), type="password")
            ucc = st.text_input("UCC / client code", value=str(_disk.get("NEO_UCC") or ""))
            mobile = st.text_input("Registered mobile (+91...)", value=str(_disk.get("NEO_MOBILE_NUMBER") or ""))
            mpin = st.text_input("MPIN (6-digit trading PIN)", value=str(_disk.get("NEO_MPIN") or ""), type="password")
            totp_seed = st.text_input("TOTP secret seed", value=str(_disk.get("NEO_TOTP_SEED") or ""), type="password",
                                      help="The Authenticator SETUP key (not the rotating 6-digit code).")
            if st.form_submit_button("Connect to Kotak Neo", width="stretch"):
                from brokers.kotak_neo import save_creds_cache as _k_save_creds
                _entered = {"NEO_CONSUMER_KEY": consumer_key.strip(), "NEO_MOBILE_NUMBER": mobile.strip(),
                            "NEO_UCC": ucc.strip(), "NEO_TOTP_SEED": totp_seed.strip(), "NEO_MPIN": mpin.strip()}
                _k_save_creds(_entered)
                try:
                    _c = get_broker("kotak_neo", consumer_key=consumer_key.strip(), mobile=mobile.strip(),
                                    ucc=ucc.strip(), mpin=mpin.strip(), totp_seed=totp_seed.strip())
                    _c.connect()
                    st.session_state["kotak_client"] = _c
                    _rerun_page()
                except Exception as e:
                    st.session_state["broker_auth_error"] = f"Connect failed: {e}"
                    _rerun_page()
    st.stop()

# Connected ---------------------------------------------------------------
st.success(f"Connected to {broker_label}.")
_c1, _c2 = st.columns([1, 1])
with _c1:
    if st.button("🔄 Refresh holdings", width="stretch"):
        with st.spinner("Refreshing holdings..."):
            pass
        _rerun_page()
with _c2:
    if st.button("Disconnect / logout", width="stretch"):
        try:
            client.logout()
        except Exception:
            pass
        st.session_state.pop(_client_key, None)
        _rerun_page()

if _is_ws:
    try:
        _accounts = client.get_accounts()
    except Exception as e:
        _accounts = []
        st.warning(f"Could not list accounts: {e}")
    if _accounts:
        _labels = {f"{a.get('nickname') or a.get('account_type')} · {a.get('base_currency') or ''} · …{str(a.get('id'))[-6:]}": str(a.get("id")) for a in _accounts}
        _cur = next((k for k, v in _labels.items() if v == str(client._resolve_account_id())), list(_labels)[0])
        _picked = st.selectbox("Wealthsimple account", list(_labels), index=list(_labels).index(_cur))
        if _labels[_picked] != str(client._resolve_account_id()):
            client.account_id = _labels[_picked]
            client._accounts_cache = None
            _rerun_page()

try:
    holdings = client.get_holdings()
except Exception as e:
    _expired = "session" in str(e).lower() and ("401" in str(e) or "expired" in str(e).lower() or "invalid" in str(e).lower())
    if _expired:
        st.session_state.pop(_client_key, None)
        if _is_ws:
            from brokers.wealthsimple import clear_session_cache as _ws_clear2
            _ws_clear2()
        else:
            from brokers.kotak_neo import clear_session_cache as _k_clear2
            _k_clear2()
        st.session_state["broker_auth_error"] = f"Session rejected — please reconnect. {e}"
        _rerun_page()
    st.error(f"Could not fetch holdings: {e}")
    st.stop()

try:
    _limits = client.get_limits()
    _cash = _limits.available_cash if _limits is not None else None
except Exception:
    _cash = None
if _cash is not None:
    st.caption(f"Available cash / buying power: {_ccy} {_cash:,.2f}")

if not holdings:
    st.info("No holdings in this account (or the account is empty).")
    st.stop()

try:
    _quotes = client.get_quotes(sorted(holdings))
except Exception:
    _quotes = {}

_rows = []
for _sym in sorted(holdings):
    _h = holdings[_sym]
    _px = _quotes.get(_sym) or _h.close_price
    _mv = (_px * _h.qty) if _px else None
    _pnl = (_mv - _h.avg_price * _h.qty) if (_mv is not None and _h.avg_price) else None
    _rows.append({
        "Symbol": _sym, "Qty": _h.qty,
        "Avg cost": _h.avg_price, "Last price": _px,
        "Market value": _mv, "P&L vs avg": _pnl,
        "Do not trade": bool(getattr(_h, "do_not_trade", False)),
    })
_df = pd.DataFrame(_rows)
_total = float(_df["Market value"].sum(skipna=True))
_df["Weight %"] = (_df["Market value"] / _total * 100) if _total > 0 else 0.0
_tagged_total = float(_df.loc[_df["Do not trade"], "Market value"].sum(skipna=True))
st.caption(
    f"{len(_df)} positions · total {_ccy} {_total:,.0f} · "
    f"tradeable (trador) {_ccy} {_total - _tagged_total:,.0f} · "
    f"do-not-trade {_ccy} {_tagged_total:,.0f}"
)
_edited = st.data_editor(
    _df, key="broker_holdings_editor", hide_index=True, width="stretch",
    height=min(420, 60 + 32 * len(_df)),
    column_config={
        "Symbol": st.column_config.TextColumn(disabled=True),
        "Qty": st.column_config.NumberColumn(disabled=True),
        "Avg cost": st.column_config.NumberColumn(disabled=True, format=f"{_ccy} %.2f"),
        "Last price": st.column_config.NumberColumn(disabled=True, format=f"{_ccy} %.2f"),
        "Market value": st.column_config.NumberColumn(disabled=True, format="%,.0f"),
        "P&L vs avg": st.column_config.NumberColumn(disabled=True, format="%,.0f"),
        "Weight %": st.column_config.NumberColumn(disabled=True, format="%.2f%%"),
        "Do not trade": st.column_config.CheckboxColumn(default=False, help="Excluded from rebalance order lists (shared with the Place-orders dialogs)."),
    },
)
_new_tags = {str(r["Symbol"]).strip().upper() for _, r in _edited.iterrows() if bool(r["Do not trade"])}
_old_tags = {r["Symbol"] for r in _rows if r["Do not trade"]}
if _new_tags != {str(s).upper() for s in _old_tags}:
    from brokers.do_not_trade import save_do_not_trade
    save_do_not_trade(_new_tags)
    st.info("Do-not-trade tags saved (shared with the Place-orders dialogs).")
    _rerun_page()
