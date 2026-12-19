"""Audit drift between a baseline configuration mapping and an observed one.

``audit_config_drift(expected, observed)`` compares two flat mappings of
configuration keys to values and classifies every difference as a
:class:`ConfigDrift`:

- ``"missing"``: the key is present in the baseline but absent from the
  observed mapping;
- ``"unexpected"``: the key is present in the observed mapping but absent from
  the baseline;
- ``"changed"``: the key is present on both sides but the values differ after
  normalization.

Values are compared in normalized form: mappings and sequences are rendered as
canonical JSON (object keys sorted recursively, compact separators, no ASCII
escaping), so mapping key order never counts as drift while list order does.
Non-JSON values are normalized through their ``repr`` tagged with the type
name, keeping ``"1"``, ``1`` and an object printing as ``1`` distinct from one
another.  The original values travel with each record so callers can still
serialize it.

The result is deterministic: :func:`audit_config_drift` returns records sorted
by key and :func:`render_report` writes sorted plain-text lines.

Only the standard library is used.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "CHANGED",
    "ConfigDrift",
    "DriftKind",
    "MISSING",
    "UNEXPECTED",
    "audit_config_drift",
    "normalize_value",
    "render_report",
]

MISSING: Literal["missing"] = "missing"
UNEXPECTED: Literal["unexpected"] = "unexpected"
CHANGED: Literal["changed"] = "changed"

DriftKind = Literal["missing", "unexpected", "changed"]

_KINDS = (MISSING, UNEXPECTED, CHANGED)
_ABSENT = object()


@dataclass(frozen=True)
class ConfigDrift:
    """One configuration key whose observed state differs from the baseline.

    ``expected`` holds the baseline value and ``observed`` the observed value;
    the absent side of a ``missing`` or ``unexpected`` record is ``None``.
    ``kind`` is authoritative because a present side may itself hold ``None``.
    Values are kept as original copies, never normalized.
    """

    key: str
    kind: DriftKind
    expected: Any = None
    observed: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError("ConfigDrift key must be a string")
        if self.kind not in _KINDS:
            raise ValueError(f"unknown ConfigDrift kind: {self.kind!r}")


def normalize_value(value: object) -> str:
    """Return the canonical string used to compare configuration values.

    Mappings and sequences are rendered as compact JSON with object keys
    sorted recursively, so equal structures always normalize to the same
    string regardless of key insertion order.  Objects JSON cannot encode are
    rendered as ``repr:<type>:<repr>`` so that, for example, ``"1"``, ``1`` and
    an object whose ``repr`` is ``1`` stay distinct.  Raises :class:`TypeError`
    when a value has no safe representation.
    """
    try:
        return "json:" + json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError):
        pass
    try:
        return f"repr:{type(value).__name__}:{value!r}"
    except Exception as exc:
        raise TypeError(
            f"value of type {type(value).__name__!r} cannot be normalized"
        ) from exc


def audit_config_drift(
    expected: Mapping[str, Any],
    observed: Mapping[str, Any],
) -> list[ConfigDrift]:
    """Compare the baseline ``expected`` mapping against ``observed``.

    Returns :class:`ConfigDrift` records sorted by key.  A key only in the
    baseline is ``missing``, a key only in ``observed`` is ``unexpected``, and
    a key in both whose normalized values differ is ``changed``.  Values that
    normalize identically produce no drift.

    Raises :class:`TypeError` when either argument is not a mapping or holds a
    key that is not a string.
    """
    baseline = _require_mapping(expected, "expected")
    actual = _require_mapping(observed, "observed")

    drifts: list[ConfigDrift] = []
    for key in sorted(baseline.keys() | actual.keys()):
        before = baseline.get(key, _ABSENT)
        after = actual.get(key, _ABSENT)
        if before is _ABSENT:
            drifts.append(ConfigDrift(key, UNEXPECTED, None, after))
        elif after is _ABSENT:
            drifts.append(ConfigDrift(key, MISSING, before, None))
        elif normalize_value(before) != normalize_value(after):
            drifts.append(ConfigDrift(key, CHANGED, before, after))
    return drifts


def render_report(drifts: list[ConfigDrift] | tuple[ConfigDrift, ...]) -> str:
    """Render drift records as a sorted plain-text report.

    Each :class:`ConfigDrift` becomes one line::

        <kind> <key>: expected=<value> observed=<value>

    Values are shown in canonical JSON form (see :func:`normalize_value`).
    Lines are sorted by key and then kind, whatever order the records arrive
    in; every line ends with a newline and an empty input renders as ``""``.

    Raises :class:`TypeError` when ``drifts`` is not a list or tuple of
    :class:`ConfigDrift` records.
    """
    if isinstance(drifts, (str, bytes, Mapping)) or not isinstance(drifts, (list, tuple)):
        raise TypeError("drifts must be a list or tuple of ConfigDrift records")
    for item in drifts:
        if not isinstance(item, ConfigDrift):
            raise TypeError("drifts must contain only ConfigDrift records")
    ordered = sorted(drifts, key=lambda drift: (drift.key, drift.kind))
    return "".join(
        f"{drift.kind} {drift.key}: expected={normalize_value(drift.expected)} "
        f"observed={normalize_value(drift.observed)}\n"
        for drift in ordered
    )


def _require_mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    for key in value:
        if not isinstance(key, str):
            raise TypeError(f"{name} keys must be strings, got {type(key).__name__}")
    return value
