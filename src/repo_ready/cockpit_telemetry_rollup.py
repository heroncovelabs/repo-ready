"""Combine latency and spend telemetry into a single Cockpit health rollup.

Inputs
------
``latency`` must be a dict with a ``p95_ms`` key: the 95th percentile latency
in milliseconds (non-negative, finite number).

``spend`` must be a dict with ``spent`` and ``budget`` keys: the amount spent
and the total budget (both finite numbers; ``spent`` >= 0, ``budget`` > 0).

Model
-----
::

    utilization_pct = spent / budget * 100

Status:

* ``critical`` when ``utilization_pct >= 100``
* ``warning``  when ``utilization_pct >= 80`` or ``p95_ms >= 5000``
* ``healthy``  otherwise

Output
------
A dict ``{'status', 'p95_ms', 'utilization_pct', 'notes'}`` where ``p95_ms``
and ``utilization_pct`` are floats (utilization rounded to two decimals) and
``notes`` is a list of human-readable strings explaining each triggered
threshold (empty when healthy).

Only the Python standard library is used.
"""

from __future__ import annotations

import math

__all__ = ["build_health_rollup"]

_WARN_UTILIZATION = 80.0
_CRITICAL_UTILIZATION = 100.0
_WARN_P95_MS = 5000.0


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _require_mapping(name: str, value: object) -> dict:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a dict, got {type(value).__name__}")
    return value


def _require_key(name: str, mapping: dict, key: str) -> object:
    if key not in mapping:
        raise ValueError(f"{name} is missing required key {key!r}")
    return mapping[key]


def build_health_rollup(latency: dict, spend: dict) -> dict:
    """Return the combined health rollup for latency and spend telemetry.

    Raises ``TypeError`` for wrong input types and ``ValueError`` for missing,
    non-finite, negative or zero-budget values.
    """
    latency = _require_mapping("latency", latency)
    spend = _require_mapping("spend", spend)

    p95_ms = _number("latency['p95_ms']", _require_key("latency", latency, "p95_ms"))
    if p95_ms < 0:
        raise ValueError(f"latency['p95_ms'] must be >= 0, got {p95_ms!r}")

    spent = _number("spend['spent']", _require_key("spend", spend, "spent"))
    budget = _number("spend['budget']", _require_key("spend", spend, "budget"))
    if spent < 0:
        raise ValueError(f"spend['spent'] must be >= 0, got {spent!r}")
    if budget <= 0:
        raise ValueError(f"spend['budget'] must be > 0, got {budget!r}")

    raw_utilization = spent / budget * 100.0
    utilization_pct = round(raw_utilization, 2)

    notes: list[str] = []
    status = "healthy"
    if raw_utilization >= _CRITICAL_UTILIZATION:
        status = "critical"
        notes.append(f"spend utilization {utilization_pct}% reached or exceeded 100%")
    elif raw_utilization >= _WARN_UTILIZATION:
        status = "warning"
        notes.append(f"spend utilization {utilization_pct}% reached or exceeded 80%")

    if p95_ms >= _WARN_P95_MS:
        if status == "healthy":
            status = "warning"
        notes.append(f"p95 latency {p95_ms}ms reached or exceeded 5000ms")

    return {
        "status": status,
        "p95_ms": p95_ms,
        "utilization_pct": utilization_pct,
        "notes": notes,
    }
