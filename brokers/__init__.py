"""Broker adapters (Indian exchanges only for now). See brokers.base for
the protocol and docs/KOTAK_NEO_PLAN.md for the Kotak connection design.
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


def get_broker(name: str, **kwargs):
    """Instantiate a registered broker adapter by name."""
    if name not in BROKERS:
        raise ValueError(f"unknown broker {name!r}; registered: {sorted(BROKERS)}")
    return BROKERS[name](**kwargs)
