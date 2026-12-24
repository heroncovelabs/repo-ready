"""Render a final Markdown Cockpit digest for one run.

:func:`render_cockpit_digest` takes a ``run_id``, a ``health`` mapping and a
``guardrails`` mapping and returns Markdown text.

``health`` keys:

* ``status`` (required): non-empty string, e.g. ``healthy``, ``degraded``,
  ``critical``.
* ``utilization_pct`` (required): number from 0 to 100 inclusive (booleans are
  rejected).
* ``events`` (optional): list of recent event strings, rendered as bullets in
  the order given. Defaults to no events.

``guardrails`` keys:

* ``passed`` (required): boolean; ``True`` when every guardrail passed.
* ``failures`` (optional): list of strings naming failed guardrails, rendered as
  bullets. Defaults to none.

The output is deterministic (no timestamps) and uses only the standard library.
Control characters in text values are replaced by spaces so they cannot break
the Markdown layout.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["render_cockpit_digest"]


def render_cockpit_digest(run_id: str, health: dict, guardrails: dict) -> str:
    """Return the Markdown digest for ``run_id`` as newline-terminated text.

    Raises ``TypeError`` for wrongly typed arguments and ``ValueError`` for a
    blank ``run_id``, an empty health status, an out-of-range utilization, or
    malformed event/failure lists.
    """
    if not isinstance(run_id, str):
        raise TypeError("run_id must be a string")
    run_id = _clean(run_id)
    if not run_id:
        raise ValueError("run_id must be non-empty")
    if not isinstance(health, Mapping):
        raise TypeError("health must be a mapping")
    if not isinstance(guardrails, Mapping):
        raise TypeError("guardrails must be a mapping")

    status = _health_status(health)
    utilization = _utilization(health)
    events = _text_list(health.get("events", []), "events")
    guardrails_passed = _guardrails_passed(guardrails)
    failures = _text_list(guardrails.get("failures", []), "failures")

    lines = [
        f"# Cockpit digest: {run_id}",
        "",
        f"- **Health status:** {status}",
        f"- **Utilization:** {_format_pct(utilization)}%",
        f"- **Guardrails:** {'PASSED' if guardrails_passed else 'FAILED'}",
        "",
        "## Guardrail failures",
        "",
    ]
    if failures:
        lines.extend(f"- {failure}" for failure in failures)
    else:
        lines.append("- None")
    lines.extend(["", "## Recent events", ""])
    if events:
        lines.extend(f"- {event}" for event in events)
    else:
        lines.append("- No recent events")
    return "\n".join(lines) + "\n"


def _health_status(health: Mapping[str, Any]) -> str:
    if "status" not in health:
        raise ValueError("health must include a status")
    status = health["status"]
    if not isinstance(status, str):
        raise TypeError("health status must be a string")
    cleaned = _clean(status)
    if not cleaned:
        raise ValueError("health status must be non-empty")
    return cleaned


def _utilization(health: Mapping[str, Any]) -> float:
    if "utilization_pct" not in health:
        raise ValueError("health must include utilization_pct")
    value = health["utilization_pct"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("utilization_pct must be a number")
    if not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError("utilization_pct must be between 0 and 100")
    return float(value)


def _guardrails_passed(guardrails: Mapping[str, Any]) -> bool:
    if "passed" not in guardrails:
        raise ValueError("guardrails must include passed")
    passed = guardrails["passed"]
    if not isinstance(passed, bool):
        raise TypeError("guardrails passed must be a boolean")
    return passed


def _text_list(value: Any, field: str) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{field} must be a list of strings")
    items: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise TypeError(f"{field} entries must be strings")
        cleaned = _clean(item)
        if not cleaned:
            raise ValueError(f"{field} entries must be non-empty")
        items.append(cleaned)
    return items


def _format_pct(value: float) -> str:
    return str(int(value)) if value.is_integer() else f"{value:g}"


def _is_control(char: str) -> bool:
    return unicodedata.category(char).startswith("C")


def _clean(text: str) -> str:
    return "".join(" " if _is_control(char) else char for char in text).strip()
