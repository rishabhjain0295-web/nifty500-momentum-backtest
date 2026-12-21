"""
Broker Holdings: live holdings from the connected broker for the selected
universe -- Kotak Neo for Indian universes, SnapTrade (Wealthsimple) for
Canada (TSX Composite + CAD-hedged CDRs). Read-only view (order placement
stays in the Backtest page's Place-orders dialog); sessions/credentials
are the same saved ones the dialogs use, so connecting here carries over
there and vice versa.

Holdings can be tagged "do not trade" (shared store with the order
dialogs): tagged names are excluded from rebalance order lists entirely.
"""
import pandas as pd
import streamlit as st

from backtest_engine import UNIVERSES, currency_for_universe, is_ca_universe, is_merged_universe, is_us_universe
from brokers import get_broker
from streamlit_cache import _save_universe_choice, sync_universe_widget

st.set_page_config(page_title="Broker Holdings", layout="wide")
st.title("Broker Holdings")
st.caption(
    "Live holdings from your connected broker for the selected universe — "
    "Kotak Neo (India) or Wealthsimple via SnapTrade (Canada). Read-only "
    "here; placing orders stays in the Backtest page's Place-orders dialog. "
    "Sessions and the do-not-trade tags are shared with that dialog."
)

with st.sidebar:
    st.header("Universe")
    universe_options = list(UNIVERSES.keys())
    sync_universe_widget("broker_universe", universe_options)
    universe_label = st.selectbox(
        "Universe", universe_options, index=universe_options.index("Nifty 500"), key="broker_universe",
        on_change=_save_universe_choice, args=("broker_universe",),
        help="Decides which broker to connect: Indian universes use Kotak Neo, "
             "Canada 500 / US CDRs (CAD Hedged) use SnapTrade to Wealthsimple.",
    )

if is_us_universe(universe_label) or is_merged_universe(universe_label):
    st.info("US universes (S&P 500 / NASDAQ-100) and the combined Canada + Nifty 500 "
            "universe have no single broker connection — use the Manual page / CSV "
            "order lists for those (per market for the combined universe). Switch to an "
            "Indian universe (Kotak Neo) or Canada 500 (SnapTrade/Wealthsimple) to view live holdings.")
    st.stop()

_is_snap = is_ca_universe(universe_label)
broker_name = "snaptrade" if _is_snap else "kotak_neo"
broker_label = "SnapTrade (Wealthsimple)" if _is_snap else "Kotak Neo"
_ccy = currency_for_universe(universe_label)
_client_key = "snap_client" if _is_snap else "kotak_client"


def _restore_client():
    """Adopt a saved session/credentials if present (validated read-only);
    returns the connected client or None (connection form shown)."""
    if _is_snap:
        from brokers.snaptrade import (
            SnapTradeSessionExpiredError, load_creds_cache as _snap_creds,
        )
        disk = _snap_creds()
        if not disk.get("ST_CLIENT_ID"):
            return None
        client = get_broker(
            "snaptrade", client_id=disk.get("ST_CLIENT_ID"), consumer_key=disk.get("ST_CONSUMER_KEY"),
            user_id=disk.get("ST_USER_ID") or None, user_secret=disk.get("ST_USER_SECRET") or None,
            account_id=disk.get("ST_ACCOUNT_ID") or None,
            mode=disk.get("ST_MODE") or "personal")
        try:
            client.connect()
        except SnapTradeSessionExpiredError as e:
            st.session_state["broker_auth_error"] = f"SnapTrade auth rejected — check credentials. {e}"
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
    if _is_snap:
        from brokers.snaptrade import DASHBOARD_URL as _SNAP_DASHBOARD_URL
        from brokers.snaptrade import load_creds_cache as _snap_load_creds2
        from brokers.snaptrade import save_creds_cache as _snap_save_creds2
        _disk = _snap_load_creds2()
        _mode_default = "Commercial API Key" if str(_disk.get("ST_MODE") or "").lower() == "commercial" else "Personal API Key"
        st.session_state.setdefault("snap_page_mode_input", _mode_default)
        _mode_label = st.selectbox("SnapTrade auth mode", ["Personal API Key", "Commercial API Key"],
                                   key="snap_page_mode_input")
        _is_comm = _mode_label.startswith("Commercial")
        _cid = st.text_input("Client ID", value=str(_disk.get("ST_CLIENT_ID") or ""), key="snap_page_client_id")
        _ckey = st.text_input("Consumer Key", value=str(_disk.get("ST_CONSUMER_KEY") or ""), type="password",
                              key="snap_page_consumer_key")
        _uid = _usecret = None
        if _is_comm:
            _uid = st.text_input("SnapTrade User ID", value=str(_disk.get("ST_USER_ID") or "trador-canada"),
                                 key="snap_page_user_id")
            _usecret = st.text_input("User Secret", value=str(_disk.get("ST_USER_SECRET") or ""), type="password",
                                     key="snap_page_user_secret")
        _acct = st.text_input("Account ID (optional)", value=str(_disk.get("ST_ACCOUNT_ID") or ""),
                              key="snap_page_account_id")

        def _collect_snap() -> dict:
            return {"ST_MODE": "commercial" if _is_comm else "personal",
                    "ST_CLIENT_ID": _cid.strip(), "ST_CONSUMER_KEY": _ckey,
                    "ST_USER_ID": (_uid or "").strip(), "ST_USER_SECRET": (_usecret or ""),
                    "ST_ACCOUNT_ID": _acct.strip()}

        _b1, _b2, _b3 = st.columns(3)
        with _b1:
            if st.button("Save & Connect to SnapTrade", width="stretch"):
                _entered = _collect_snap()
                _snap_save_creds2(_entered)
                try:
                    _c = get_broker("snaptrade", client_id=_entered["ST_CLIENT_ID"],
                                    consumer_key=_entered["ST_CONSUMER_KEY"],
                                    user_id=_entered["ST_USER_ID"] or None,
                                    user_secret=_entered["ST_USER_SECRET"] or None,
                                    account_id=_entered["ST_ACCOUNT_ID"] or None,
                                    mode=_entered["ST_MODE"])
                    _c.connect()
                    st.session_state["snap_client"] = _c
                    st.rerun()
                except Exception as e:
                    st.session_state["broker_auth_error"] = f"Connect failed: {e}"
                    st.rerun()
        with _b2:
            if _is_comm and st.button("Register SnapTrade user", width="stretch"):
                _entered = _collect_snap()
                _snap_save_creds2(_entered)
                try:
                    _c = get_broker("snaptrade", client_id=_entered["ST_CLIENT_ID"],
                                    consumer_key=_entered["ST_CONSUMER_KEY"], mode="commercial")
                    _secret = _c.register_user(_entered["ST_USER_ID"] or "trador-canada")
                    st.session_state["snap_page_user_secret"] = _secret
                    _snap_save_creds2({**_entered, "ST_USER_SECRET": _secret, "ST_USER_ID": _c.user_id})
                    st.success("SnapTrade user registered — secret saved. Now open the portal and connect Wealthsimple.")
                except Exception as e:
                    st.error(f"Register failed: {e}")
        with _b3:
            if st.button("Connect Wealthsimple (portal)", width="stretch"):
                if _is_comm:
                    _entered = _collect_snap()
                    try:
                        _c = get_broker("snaptrade", client_id=_entered["ST_CLIENT_ID"],
                                        consumer_key=_entered["ST_CONSUMER_KEY"],
                                        user_id=_entered["ST_USER_ID"] or None,
                                        user_secret=_entered["ST_USER_SECRET"] or None,
                                        mode="commercial")
                        st.link_button("Open SnapTrade Connection Portal (5 min)",
                                       _c.login_portal_url(), width="stretch")
                    except Exception as e:
                        st.error(f"Portal link failed: {e}")
                else:
                    st.link_button("Open SnapTrade Dashboard", _SNAP_DASHBOARD_URL, width="stretch")
        st.caption("After connecting Wealthsimple in the portal/dashboard, click Save & Connect here "
                   "(or Refresh holdings once connected).")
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
                    st.rerun()
                except Exception as e:
                    st.session_state["broker_auth_error"] = f"Connect failed: {e}"
                    st.rerun()
    st.stop()

# Connected ---------------------------------------------------------------
st.success(f"Connected to {broker_label}.")
_c1, _c2 = st.columns([1, 1])
with _c1:
    if st.button("🔄 Refresh holdings", width="stretch"):
        with st.spinner("Refreshing holdings..."):
            pass
        st.rerun()
with _c2:
    if st.button("Disconnect / logout", width="stretch"):
        try:
            client.logout()
        except Exception:
            pass
        st.session_state.pop(_client_key, None)
        st.rerun()

_selected_account_label = "Kotak Neo demat account"
if _is_snap:
    try:
        _accounts = client.get_accounts()
    except Exception as e:
        _accounts = []
        st.warning(f"Could not list accounts: {e}")
    if _accounts:
        _labels: dict[str, str] = {}
        for _a in _accounts:
            _lab = client.account_label(_a)
            _base, _n = _lab, 2
            while _lab in _labels:
                _lab = f"{_base} ({_n})"
                _n += 1
            _labels[_lab] = str(_a.get("id"))
        _cur = next((k for k, v in _labels.items() if v == str(client._resolve_account_id())), list(_labels)[0])
        _selected_account_label = _cur
        _picked = st.selectbox("SnapTrade account", list(_labels), index=list(_labels).index(_cur))
        if _labels[_picked] != str(client._resolve_account_id()):
            client.account_id = _labels[_picked]
            client._accounts_cache = None
            st.rerun()
    else:
        st.info("No brokerage account linked yet — connect Wealthsimple via the SnapTrade portal/dashboard "
                "(Place-orders dialog has the portal link), then Refresh holdings.")

try:
    holdings = client.get_holdings()
except Exception as e:
    _expired = "session" in str(e).lower() and ("401" in str(e) or "expired" in str(e).lower() or "invalid" in str(e).lower())
    if _expired:
        st.session_state.pop(_client_key, None)
        st.session_state["broker_auth_error"] = f"Session rejected — please reconnect. {e}"
        st.rerun()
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
    st.info(f"No holdings in {_selected_account_label} (or the account is empty). "
            "If you expected positions, pick a different account above.")
    st.stop()

try:
    _quotes = client.get_quotes(sorted(holdings))
except Exception:
    _quotes = {}

_rows = []
for _sym in sorted(holdings):
    _h = holdings[_sym]
    _px = _quotes.get(_sym) or _h.close_price
    # Exact units (incl. fractional, SnapTrade) so market value/total
    # match the broker; whole-share qty understates by fractional parts.
    _uq = _h.units if getattr(_h, "units", None) is not None else _h.qty
    _mv = (_px * _uq) if _px else None
    _pnl = (_mv - _h.avg_price * _uq) if (_mv is not None and _h.avg_price) else None
    _rows.append({
        "Symbol": _sym, "Qty": _uq,
        "Avg cost": _h.avg_price, "Last price": _px,
        "Market value": _mv, "P&L vs avg": _pnl,
        "Do not trade": bool(getattr(_h, "do_not_trade", False)),
    })
_df = pd.DataFrame(_rows)
_total = float(_df["Market value"].sum(skipna=True))
_df["Weight %"] = (_df["Market value"] / _total * 100) if _total > 0 else 0.0
_tagged_total = float(_df.loc[_df["Do not trade"], "Market value"].sum(skipna=True))
st.markdown(f"**Holdings in {_selected_account_label}**")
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
    st.rerun()
