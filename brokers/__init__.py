"""Broker adapters: Kotak Neo (India) + Wealthsimple (Canada). See
brokers.base for the protocol, docs/KOTAK_NEO_PLAN.md for Kotak, and
brokers/wealthsimple.py for the (unofficial) Wealthsimple connection.
Add a broker = add one module implementing BrokerClient + register here.
"""
from brokers.base import BrokerClient, Holding, Limits, OrderRequest, OrderResult
from brokers.manual import ManualBrokerClient

BROKERS: dict[str, type] = {"manual": ManualBrokerClient}

try:  # optional dependency (official SDK needs Python >= 3.10); REST fallback needs only requests+pyotp
    from brokers.kotak_neo import KotakNeoClient

    BROKERS["kotak_neo"] = KotakNeoClient
except Exception:  # pragma: no cover - missing requests/pyotp
    pass

try:  # REST + pyotp only (curl_cffi used opportunistically if installed)
    from brokers.wealthsimple import WealthsimpleClient

    BROKERS["wealthsimple"] = WealthsimpleClient
except Exception:  # pragma: no cover - missing requests/pyotp
    pass

try:  # SnapTrade partner API (signed requests; stdlib + requests only)
    from brokers.snaptrade import SnapTradeClient

    BROKERS["snaptrade"] = SnapTradeClient
except Exception:  # pragma: no cover - missing requests
    pass


def get_broker(name: str, **kwargs):
    """Instantiate a registered broker adapter by name."""
    if name not in BROKERS:
        raise ValueError(f"unknown broker {name!r}; registered: {sorted(BROKERS)}")
    return BROKERS[name](**kwargs)
