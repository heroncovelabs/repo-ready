"""Backward-compatibility check between two JSON schema property maps (variant d28a-089).

A property map is the value of a JSON schema ``properties`` keyword: a mapping
from property name to a subschema.  Only the ``type`` keyword of each subschema
is inspected; a subschema without ``type`` accepts every JSON type.

Two kinds of breaking change are reported:

* ``required_removed`` - a key required by the old schema is missing from the
  new property map.
* ``type_narrowed`` - the new subschema no longer accepts some JSON type the old
  one accepted (``integer`` is considered a subset of ``number``).

The module is pure: inputs are never mutated and results are deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "JSON_TYPES",
    "REQUIRED_REMOVED",
    "TYPE_NARROWED",
    "CompatIssue",
    "CompatReport",
    "check_schema_compat",
]

JSON_TYPES: frozenset[str] = frozenset(
    {"array", "boolean", "integer", "null", "number", "object", "string"}
)
REQUIRED_REMOVED = "required_removed"
TYPE_NARROWED = "type_narrowed"


@dataclass(frozen=True)
class CompatIssue:
    """A single backward-incompatible change for one property."""

    kind: str
    key: str
    message: str
    lost_types: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "key": self.key,
            "message": self.message,
            "lost_types": list(self.lost_types),
        }


@dataclass(frozen=True)
class CompatReport:
    """All issues found, sorted by ``(key, kind)``."""

    issues: tuple[CompatIssue, ...]

    @property
    def is_compatible(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_compatible": self.is_compatible,
            "issues": [issue.to_dict() for issue in self.issues],
        }


def check_schema_compat(
    old_properties: Mapping[str, Any],
    new_properties: Mapping[str, Any],
    required: Iterable[str] = (),
) -> CompatReport:
    """Compare ``old_properties`` with ``new_properties``.

    ``required`` lists the keys the old schema requires; each must be a
    property of ``old_properties``.  Raises ``TypeError`` for values of the
    wrong type and ``ValueError`` for malformed but well-typed values.
    """
    old_types = _parse_property_map(old_properties, "old_properties")
    new_types = _parse_property_map(new_properties, "new_properties")
    required_keys = _parse_required(required, old_types)

    issues: list[CompatIssue] = []
    for key in sorted(old_types):
        if key not in new_types:
            if key in required_keys:
                issues.append(
                    CompatIssue(
                        kind=REQUIRED_REMOVED,
                        key=key,
                        message=f"required property {key!r} was removed",
                    )
                )
            continue
        lost = _lost_types(old_types[key], new_types[key])
        if lost:
            issues.append(
                CompatIssue(
                    kind=TYPE_NARROWED,
                    key=key,
                    message=f"property {key!r} no longer accepts type(s): {', '.join(lost)}",
                    lost_types=lost,
                )
            )
    return CompatReport(issues=tuple(issues))


def _lost_types(old: frozenset[str], new: frozenset[str]) -> tuple[str, ...]:
    accepted = set(new)
    if "number" in accepted:
        accepted.add("integer")
    return tuple(sorted(old - accepted))


def _parse_property_map(value: Any, name: str) -> dict[str, frozenset[str]]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")
    parsed: dict[str, frozenset[str]] = {}
    for key, schema in value.items():
        if not isinstance(key, str):
            raise TypeError(f"{name} keys must be strings, got {type(key).__name__}")
        if not key:
            raise ValueError(f"{name} keys must be non-empty strings")
        parsed[key] = _parse_types(schema, f"{name}[{key!r}]")
    return parsed


def _parse_types(schema: Any, where: str) -> frozenset[str]:
    if not isinstance(schema, Mapping):
        raise TypeError(f"{where} must be a mapping, got {type(schema).__name__}")
    if "type" not in schema:
        return JSON_TYPES
    declared = schema["type"]
    if isinstance(declared, str):
        names = [declared]
    elif isinstance(declared, (list, tuple)):
        names = list(declared)
        if not names:
            raise ValueError(f"{where}.type must not be an empty list")
    else:
        raise TypeError(
            f"{where}.type must be a string or list of strings, got {type(declared).__name__}"
        )
    for type_name in names:
        if not isinstance(type_name, str):
            raise TypeError(f"{where}.type entries must be strings, got {type(type_name).__name__}")
        if type_name not in JSON_TYPES:
            raise ValueError(f"{where}.type has unknown JSON type {type_name!r}")
    if len(set(names)) != len(names):
        raise ValueError(f"{where}.type contains duplicate entries")
    return frozenset(names)


def _parse_required(required: Any, old_types: Mapping[str, frozenset[str]]) -> frozenset[str]:
    if isinstance(required, (str, bytes)) or not isinstance(required, Iterable):
        raise TypeError(f"required must be an iterable of strings, got {type(required).__name__}")
    keys: set[str] = set()
    for key in required:
        if not isinstance(key, str):
            raise TypeError(f"required entries must be strings, got {type(key).__name__}")
        if key in keys:
            raise ValueError(f"required contains duplicate key {key!r}")
        if key not in old_types:
            raise ValueError(f"required key {key!r} is not a property of old_properties")
        keys.add(key)
    return frozenset(keys)
