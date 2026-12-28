"""Backward-compatibility check between two JSON Schema object definitions.

:func:`check_compatibility` compares an ``old`` and a ``new`` object schema of
the form ``{"properties": {name: {"type": ...}}, "required": [name, ...]}``
and reports changes that can break data or consumers written against the old
schema:

* ``removed_required`` -- a key required by the old schema that the new
  schema no longer declares at all (neither in ``properties`` nor in
  ``required``).
* ``narrowed_type`` -- a property present in both schemas whose new ``type``
  rejects JSON types the old one accepted.  A missing ``type`` accepts every
  JSON type, and ``"number"`` also accepts ``"integer"``.

Inputs are validated strictly and never mutated; malformed schemas raise
:class:`SchemaCompatError`.  Issues are sorted by key and then kind, so the
report is deterministic for equal inputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

JSON_TYPES: frozenset[str] = frozenset(
    {"array", "boolean", "integer", "null", "number", "object", "string"}
)

REMOVED_REQUIRED = "removed_required"
NARROWED_TYPE = "narrowed_type"


class SchemaCompatError(ValueError):
    """Raised when a schema passed to :func:`check_compatibility` is malformed."""


@dataclass(frozen=True, order=True)
class CompatIssue:
    """One backward-incompatible change for a single property key."""

    key: str
    kind: str
    message: str


@dataclass(frozen=True)
class CompatReport:
    """All incompatibilities found, sorted by ``(key, kind)``."""

    issues: tuple[CompatIssue, ...] = ()

    @property
    def is_compatible(self) -> bool:
        return not self.issues


@dataclass(frozen=True)
class _ParsedSchema:
    properties: dict[str, frozenset[str]]
    required: frozenset[str]


def check_compatibility(old: Mapping[str, Any], new: Mapping[str, Any]) -> CompatReport:
    """Report changes in ``new`` that break compatibility with ``old``."""
    old_schema = _parse_schema(old, "old")
    new_schema = _parse_schema(new, "new")
    new_keys = new_schema.properties.keys() | new_schema.required

    issues: list[CompatIssue] = []
    for key in old_schema.required - new_keys:
        issues.append(
            CompatIssue(key, REMOVED_REQUIRED, f"required key {key!r} was removed")
        )
    for key in old_schema.properties.keys() & new_schema.properties.keys():
        lost = old_schema.properties[key] - new_schema.properties[key]
        if lost:
            issues.append(
                CompatIssue(
                    key,
                    NARROWED_TYPE,
                    f"type of {key!r} no longer accepts: {', '.join(sorted(lost))}",
                )
            )
    return CompatReport(tuple(sorted(issues)))


def _parse_schema(schema: object, label: str) -> _ParsedSchema:
    if not isinstance(schema, Mapping):
        raise SchemaCompatError(
            f"{label} schema must be a mapping, got {type(schema).__name__}"
        )

    raw_properties = schema.get("properties", {})
    if not isinstance(raw_properties, Mapping):
        raise SchemaCompatError(f"{label} schema: 'properties' must be a mapping")
    properties: dict[str, frozenset[str]] = {}
    for key, spec in raw_properties.items():
        _check_key(key, f"{label} schema: property names")
        if not isinstance(spec, Mapping):
            raise SchemaCompatError(
                f"{label} schema: property {key!r} must be a mapping, "
                f"got {type(spec).__name__}"
            )
        properties[key] = _accepted_types(spec, f"{label} schema: property {key!r}")

    raw_required = schema.get("required", [])
    if not isinstance(raw_required, (list, tuple)):
        raise SchemaCompatError(f"{label} schema: 'required' must be a list of strings")
    for key in raw_required:
        _check_key(key, f"{label} schema: 'required' entries")
    required = frozenset(raw_required)
    if len(required) != len(raw_required):
        raise SchemaCompatError(f"{label} schema: 'required' contains duplicate keys")

    return _ParsedSchema(properties, required)


def _check_key(key: object, context: str) -> None:
    if not isinstance(key, str) or not key:
        raise SchemaCompatError(f"{context} must be non-empty strings, got {key!r}")


def _accepted_types(spec: Mapping[str, Any], context: str) -> frozenset[str]:
    if "type" not in spec:
        return JSON_TYPES
    raw = spec["type"]
    names = [raw] if isinstance(raw, str) else raw
    if not isinstance(names, (list, tuple)) or not names:
        raise SchemaCompatError(
            f"{context}: 'type' must be a type name or a non-empty list of type names"
        )
    for name in names:
        if not isinstance(name, str) or name not in JSON_TYPES:
            raise SchemaCompatError(f"{context}: unknown JSON type {name!r}")
    types = frozenset(names)
    if len(types) != len(names):
        raise SchemaCompatError(f"{context}: 'type' contains duplicate names")
    if "number" in types:
        types |= {"integer"}
    return types
