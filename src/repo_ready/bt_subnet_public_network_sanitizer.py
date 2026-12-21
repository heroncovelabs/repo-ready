"""Sanitizer and verifier for public network status payloads.

A public payload is defined by an allowlist, so it carries no numbers and no
free text at all::

    {
        "status": "operational",              # required, one of STATUSES
        "capacity": "high",                   # optional, one of CAPACITY_BANDS
        "updated_at": "2026-01-31T12:00:00Z", # optional, UTC, whole seconds
        "components": [                       # optional
            {"name": "public repo", "status": "operational"},
        ],
        "signed_by": "The Ormas team",        # optional on input
    }

:func:`sanitize_status` builds a fresh payload holding only those values, and
:func:`verify_public_payload` reports everything that falls outside them,
labelling per-miner data, client reserve data and estimator internals.

Findings and error messages never repeat input keys or values, so they are
safe to publish too.  Only the Python standard library is used, and identical
inputs always yield identical results.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

__all__ = [
    "CAPACITY_BANDS",
    "CLIENT_RESERVE",
    "COMPONENTS",
    "ESTIMATOR_INTERNAL",
    "INVALID_VALUE",
    "PER_MINER",
    "SIGNATURE",
    "STATUSES",
    "UNLISTED_FIELD",
    "Finding",
    "is_public_safe",
    "render_public_json",
    "sanitize_status",
    "verify_public_payload",
]

# Ordered from best to worst.
STATUSES: tuple[str, ...] = ("operational", "maintenance", "degraded", "outage")
CAPACITY_BANDS: tuple[str, ...] = ("low", "moderate", "high")
COMPONENTS: tuple[str, ...] = ("public repo", "private repo", "Graded")
SIGNATURE = "The Ormas team"

PER_MINER = "per-miner-data"
CLIENT_RESERVE = "client-reserve"
ESTIMATOR_INTERNAL = "estimator-internal"
UNLISTED_FIELD = "unlisted-field"
INVALID_VALUE = "invalid-value"

_TOP_FIELDS = frozenset({"status", "capacity", "updated_at", "components", "signed_by"})
_COMPONENT_FIELDS = frozenset({"name", "status"})

# category -> (fragments matched anywhere, words matched exactly)
_MARKERS: dict[str, tuple[tuple[str, ...], frozenset[str]]] = {
    PER_MINER: (("miner", "hotkey", "coldkey"), frozenset({"uid", "uids"})),
    CLIENT_RESERVE: (("reserve", "margin", "escrow"), frozenset({"balance", "balances"})),
    ESTIMATOR_INTERNAL: (
        ("estimat", "coefficient", "posterior", "variance"),
        frozenset({"prior", "priors", "weight", "weights", "confidence", "samples"}),
    ),
}

# Substrate-style account addresses identify a single participant.
_ADDRESS = re.compile(r"(?<![0-9A-Za-z])5[1-9A-HJ-NP-Za-km-z]{47}(?![0-9A-Za-z])")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_MAX_DEPTH = 32


@dataclass(frozen=True, order=True)
class Finding:
    """One reason a payload is not safe to publish.

    ``path`` names only allowlisted fields and list positions; any other key
    appears as ``*``.
    """

    path: str
    category: str


def _categories(text: str) -> set[str]:
    """Return the sensitive categories that ``text`` appears to belong to."""
    words = set(re.split(r"[^a-z]+", _CAMEL.sub(" ", text).lower()))
    squashed = re.sub(r"[^a-z]", "", text.lower())
    found = {
        category
        for category, (fragments, exact) in _MARKERS.items()
        if words & exact or any(fragment in squashed for fragment in fragments)
    }
    if _ADDRESS.search(text):
        found.add(PER_MINER)
    return found


def _is_choice(value: object, choices: tuple[str, ...]) -> bool:
    # Exact type: a str subclass could compare equal yet serialise differently.
    return type(value) is str and value in choices


def _is_timestamp(value: object) -> bool:
    if type(value) is not str or not _TIMESTAMP.fullmatch(value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return False
    return True


def _scan(value: object, path: str, found: set[Finding], depth: int, active: set[int]) -> None:
    """Label sensitive content anywhere inside a rejected ``value``."""
    if isinstance(value, str):
        found.update(Finding(path, category) for category in _categories(value))
        return
    if not isinstance(value, (Mapping, list, tuple, set, frozenset)):
        return
    if depth >= _MAX_DEPTH or id(value) in active:
        return
    active.add(id(value))
    if isinstance(value, Mapping):
        for key, item in value.items():
            child = f"{path}.*"
            _scan(key, child, found, depth + 1, active)
            _scan(item, child, found, depth + 1, active)
    else:
        for item in value:
            _scan(item, f"{path}[*]", found, depth + 1, active)
    active.remove(id(value))


def _reject(value: object, path: str, category: str, found: set[Finding]) -> None:
    found.add(Finding(path, category))
    _scan(value, path, found, 0, set())


def _check_unlisted(
    mapping: Mapping[object, object], allowed: frozenset[str], path: str, found: set[Finding]
) -> None:
    for key, value in mapping.items():
        if type(key) is str and key in allowed:
            continue
        child = f"{path}.*"
        _reject(value, child, UNLISTED_FIELD, found)
        _scan(key, child, found, 0, set())


def _check_components(components: object, found: set[Finding]) -> None:
    path = "$.components"
    if not isinstance(components, (list, tuple)):
        _reject(components, path, INVALID_VALUE, found)
        return
    seen: set[str] = set()
    for index, entry in enumerate(components):
        where = f"{path}[{index}]"
        if not isinstance(entry, Mapping):
            _reject(entry, where, INVALID_VALUE, found)
            continue
        _check_unlisted(entry, _COMPONENT_FIELDS, where, found)
        name = entry.get("name")
        if not _is_choice(name, COMPONENTS) or name in seen:
            _reject(name, f"{where}.name", INVALID_VALUE, found)
        else:
            seen.add(name)
        status = entry.get("status")
        if not _is_choice(status, STATUSES):
            _reject(status, f"{where}.status", INVALID_VALUE, found)


def verify_public_payload(payload: object) -> tuple[Finding, ...]:
    """Return the sorted findings for ``payload``; empty means safe to publish."""
    found: set[Finding] = set()
    if not isinstance(payload, Mapping):
        _reject(payload, "$", INVALID_VALUE, found)
        return tuple(sorted(found))

    _check_unlisted(payload, _TOP_FIELDS, "$", found)
    checks = {
        "status": lambda value: _is_choice(value, STATUSES),
        "capacity": lambda value: _is_choice(value, CAPACITY_BANDS),
        "updated_at": _is_timestamp,
        "signed_by": lambda value: _is_choice(value, (SIGNATURE,)),
    }
    for field, is_valid in checks.items():
        if field in payload and not is_valid(payload[field]):
            _reject(payload[field], f"$.{field}", INVALID_VALUE, found)
    if "status" not in payload:
        found.add(Finding("$.status", INVALID_VALUE))
    if "components" in payload:
        _check_components(payload["components"], found)
    return tuple(sorted(found))


def is_public_safe(payload: object) -> bool:
    """Return ``True`` when :func:`verify_public_payload` finds nothing."""
    return not verify_public_payload(payload)


def _sanitize_components(components: object) -> list[dict[str, str]]:
    if not isinstance(components, (list, tuple)):
        return []
    worst: dict[str, int] = {}
    for entry in components:
        if not isinstance(entry, Mapping):
            continue
        name = entry.get("name")
        status = entry.get("status")
        if _is_choice(name, COMPONENTS) and _is_choice(status, STATUSES):
            worst[name] = max(worst.get(name, 0), STATUSES.index(status))
    return [{"name": name, "status": STATUSES[worst[name]]} for name in COMPONENTS if name in worst]


def sanitize_status(payload: Mapping[str, object]) -> dict[str, object]:
    """Return a new public payload built only from allowlisted values.

    Unlisted fields, invalid optional values and invalid components are
    dropped.  Repeated components keep their worst status, and the result is
    always signed by :data:`SIGNATURE`.

    Raises ``TypeError`` if ``payload`` is not a mapping and ``ValueError`` if
    it has no valid ``status``, since there is nothing safe to report then.
    """
    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a mapping")
    status = payload.get("status")
    if not _is_choice(status, STATUSES):
        raise ValueError(f"status must be one of {', '.join(STATUSES)}")

    public: dict[str, object] = {"status": status}
    capacity = payload.get("capacity")
    if _is_choice(capacity, CAPACITY_BANDS):
        public["capacity"] = capacity
    updated_at = payload.get("updated_at")
    if _is_timestamp(updated_at):
        public["updated_at"] = updated_at
    components = _sanitize_components(payload.get("components"))
    if components:
        public["components"] = components
    public["signed_by"] = SIGNATURE
    return public


def render_public_json(payload: Mapping[str, object]) -> str:
    """Sanitize ``payload`` and serialise it as deterministic JSON."""
    return json.dumps(sanitize_status(payload), indent=2, sort_keys=True) + "\n"
