"""
Persistent "do not trade" tags for broker holdings (e.g. LIQUIDBEES held
as a cash sweep, or long-term positions outside the strategy). Tagged
symbols are excluded from order-list diffs entirely: no exit sells, and
their quantity never offsets target buys (see order_list_engine).

Stored on this host only, gitignored, 0600 -- same pattern as the Kotak
session/creds caches (.streamlit/kotak_donottrade.json).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

DO_NOT_TRADE_PATH = Path(__file__).resolve().parent.parent / ".streamlit" / "kotak_donottrade.json"

# Seeded defaults: liquid-fund ETFs held as cash equivalents are never
# strategy sells. Users can untag below / in the dialog.
DEFAULT_DO_NOT_TRADE = {"LIQUIDBEES"}


def load_do_not_trade() -> set[str]:
    """Tagged symbols (uppercased). Falls back to DEFAULT_DO_NOT_TRADE
    when nothing has been saved yet on this host."""
    try:
        if DO_NOT_TRADE_PATH.exists():
            payload = json.loads(DO_NOT_TRADE_PATH.read_text())
            return {str(s).strip().upper() for s in payload.get("symbols", []) if str(s).strip()}
    except Exception:
        pass
    return set(DEFAULT_DO_NOT_TRADE)


def save_do_not_trade(symbols: set[str]) -> None:
    """Persist the tagged set (0600). Best-effort; in-memory caller state
    still works if the write fails."""
    try:
        DO_NOT_TRADE_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {"symbols": sorted({str(s).strip().upper() for s in symbols if str(s).strip()})}
        DO_NOT_TRADE_PATH.write_text(json.dumps(payload))
        try:
            os.chmod(DO_NOT_TRADE_PATH, 0o600)
        except Exception:
            pass
    except Exception:
        pass


def apply_do_not_trade(holdings: dict, tagged: set[str] | None = None) -> dict:
    """Return a copy of holdings with do_not_trade set from the tag store."""
    tags = load_do_not_trade() if tagged is None else {str(s).strip().upper() for s in tagged}
    out = {}
    for sym, h in holdings.items():
        h.do_not_trade = str(sym).strip().upper() in tags
        out[sym] = h
    return out
