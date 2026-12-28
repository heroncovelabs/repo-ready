"""Backward-compatibility check between two JSON schema property maps.

A property map maps each property name to a property schema::

    {"id": {"type": "integer", "required": True},
     "tags": {"type": ["array", "null"]}}

Each property schema must carry a ``type`` (a JSON Schema type name or a
non-empty list of distinct type names) and may carry a boolean ``required``
flag (default ``False``).  Other keys such as ``description`` are ignored.

:func:`check_compat` compares an old map against a new one and reports:

* ``removed_required`` -- a property required by the old map is absent from
  the new map;
* ``narrowed_type`` -- a property present in both maps accepts fewer types
  in the new map.  ``integer`` counts as a subset of ``number``, so
  ``integer`` -> ``number`` is a widening and ``number`` -> ``integer`` a
  narrowing.

Issues are sorted by property name and then kind so output is deterministic.
The module is pure: it never mutates its inputs and has no side effects.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

REMOVED_REQUIRED = "removed_required"
NARROWED_TYPE = "narrowed_type"

JSON_TYPES = frozenset(
    {"array", "boolean", "integer", "null", "number", "object", "string"}
)


@dataclass(frozen=True)
class PropertySpec:
    """Validated property schema: accepted types and whether it is required."""

    types: frozenset[str]
    required: bool = False


@dataclass(frozen=True)
class CompatIssue:
    """A single backward-incompatible change to one property."""

    kind: str
    key: str
    detail: str


@dataclass(frozen=True)
class CompatReport:
    """Result of :func:`check_compat`; ``issues`` is sorted by key then kind."""

    issues: tuple[CompatIssue, ...]

    @property
    def compatible(self) -> bool:
        """Return ``True`` when no incompatible change was found."""
        return not self.issues


def parse_property_map(
    properties: object, *, label: str = "schema"
) -> dict[str, PropertySpec]:
    """Validate a property map and return it as ``{name: PropertySpec}``.

    Raises ``TypeError`` when a value has the wrong type and ``ValueError``
    when a value has the right type but is not acceptable.  ``label`` names
    the map in error messages.
    """
    if not isinstance(properties, Mapping):
        raise TypeError(f"{label} must be a mapping of property names to schemas")
    parsed: dict[str, PropertySpec] = {}
    for key, spec in properties.items():
        if not isinstance(key, str):
            raise TypeError(f"{label} property names must be strings")
        if not key:
            raise ValueError(f"{label} property names must be non-empty")
        parsed[key] = _parse_spec(spec, f"{label} property {key!r}")
    return parsed


def check_compat(old: object, new: object) -> CompatReport:
    """Compare ``old`` and ``new`` property maps for backward compatibility.

    Both maps are validated with :func:`parse_property_map` before any
    comparison, so malformed input raises instead of producing a report.
    """
    old_specs = parse_property_map(old, label="old schema")
    new_specs = parse_property_map(new, label="new schema")

    issues: list[CompatIssue] = []
    for key, old_spec in old_specs.items():
        new_spec = new_specs.get(key)
        if new_spec is None:
            if old_spec.required:
                issues.append(
                    CompatIssue(REMOVED_REQUIRED, key, "required property was removed")
                )
            continue
        lost = sorted(t for t in old_spec.types if not _accepts(new_spec.types, t))
        if lost:
            issues.append(
                CompatIssue(NARROWED_TYPE, key, "no longer accepts " + ", ".join(lost))
            )
    issues.sort(key=lambda issue: (issue.key, issue.kind))
    return CompatReport(tuple(issues))


def _accepts(types: frozenset[str], json_type: str) -> bool:
    return json_type in types or (json_type == "integer" and "number" in types)


def _parse_spec(spec: Any, where: str) -> PropertySpec:
    if not isinstance(spec, Mapping):
        raise TypeError(f"{where} must be a mapping")
    if "type" not in spec:
        raise ValueError(f"{where} is missing 'type'")
    required = spec.get("required", False)
    if not isinstance(required, bool):
        raise TypeError(f"{where} 'required' must be a boolean")
    return PropertySpec(_parse_types(spec["type"], where), required)


def _parse_types(value: Any, where: str) -> frozenset[str]:
    names = [value] if isinstance(value, str) else value
    if not isinstance(names, (list, tuple)):
        raise TypeError(f"{where} 'type' must be a string or a list of strings")
    if not names:
        raise ValueError(f"{where} 'type' must not be empty")
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"{where} 'type' entries must be strings")
        if name not in JSON_TYPES:
            raise ValueError(f"{where} has unknown type {name!r}")
    if len(set(names)) != len(names):
        raise ValueError(f"{where} 'type' must not repeat entries")
    return frozenset(names)
