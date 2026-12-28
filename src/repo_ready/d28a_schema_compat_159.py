"""Backward-compatibility check between two JSON schema property maps.

A *property map* is a mapping of property name to a property spec such as
``{"type": "string", "required": True}``.  ``type`` is mandatory and is either
one JSON Schema type name or a non-empty list of distinct type names;
``required`` is optional and defaults to ``False``.  Any other spec keys
(``description``, ``format``, ...) are accepted and ignored.

:func:`check_schema_compat` compares an ``old`` map against a ``new`` map and
reports two kinds of breaking change:

- ``removed_required``: a property required in ``old`` is absent from ``new``.
- ``type_narrowed``: a property present in both maps no longer accepts every
  type it accepted before.  ``"number"`` is treated as accepting
  ``"integer"`` values, so ``integer -> number`` is a widening.

Issues are sorted by property name and then kind, so output is deterministic.
Malformed input raises :class:`SchemaCompatError` naming the offending record.
The module is pure: it never mutates its inputs and uses only the standard
library.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "JSON_TYPES",
    "REMOVED_REQUIRED",
    "TYPE_NARROWED",
    "CompatIssue",
    "CompatReport",
    "PropertySpec",
    "SchemaCompatError",
    "check_schema_compat",
    "parse_property_map",
]

JSON_TYPES = frozenset(
    {"array", "boolean", "integer", "null", "number", "object", "string"}
)
REMOVED_REQUIRED = "removed_required"
TYPE_NARROWED = "type_narrowed"


class SchemaCompatError(ValueError):
    """Raised when a property map or one of its specs is malformed."""


@dataclass(frozen=True)
class PropertySpec:
    """A validated property: its accepted types (sorted) and requiredness."""

    name: str
    types: tuple[str, ...]
    required: bool = False

    def accepts(self, json_type: str) -> bool:
        if json_type in self.types:
            return True
        return json_type == "integer" and "number" in self.types


@dataclass(frozen=True)
class CompatIssue:
    """One backward-incompatible change to a single property."""

    key: str
    kind: str
    message: str
    old_types: tuple[str, ...]
    new_types: tuple[str, ...]


@dataclass(frozen=True)
class CompatReport:
    """All issues found between two property maps, in deterministic order."""

    issues: tuple[CompatIssue, ...]

    @property
    def compatible(self) -> bool:
        return not self.issues

    def keys_with(self, kind: str) -> tuple[str, ...]:
        return tuple(issue.key for issue in self.issues if issue.kind == kind)


def _parse_types(label: str, raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        names = [raw]
    elif isinstance(raw, (list, tuple)):
        if not raw:
            raise SchemaCompatError(f"{label}: 'type' list must not be empty")
        names = list(raw)
    else:
        raise SchemaCompatError(
            f"{label}: 'type' must be a string or list of strings, "
            f"got {type(raw).__name__}"
        )
    for name in names:
        if not isinstance(name, str):
            raise SchemaCompatError(
                f"{label}: type names must be strings, got {type(name).__name__}"
            )
        if name not in JSON_TYPES:
            raise SchemaCompatError(f"{label}: unknown JSON type {name!r}")
    if len(set(names)) != len(names):
        raise SchemaCompatError(f"{label}: duplicate type names in {names!r}")
    return tuple(sorted(names))


def _parse_spec(label: str, name: str, raw: Any) -> PropertySpec:
    if not isinstance(raw, Mapping):
        raise SchemaCompatError(
            f"{label}: spec must be a mapping, got {type(raw).__name__}"
        )
    if "type" not in raw:
        raise SchemaCompatError(f"{label}: missing 'type'")
    required = raw.get("required", False)
    if not isinstance(required, bool):
        raise SchemaCompatError(
            f"{label}: 'required' must be a bool, got {type(required).__name__}"
        )
    return PropertySpec(name, _parse_types(label, raw["type"]), required)


def parse_property_map(
    properties: Mapping[str, Any], *, label: str = "schema"
) -> dict[str, PropertySpec]:
    """Validate ``properties`` and return its specs keyed by property name."""
    if not isinstance(properties, Mapping):
        raise SchemaCompatError(
            f"{label}: property map must be a mapping, "
            f"got {type(properties).__name__}"
        )
    parsed: dict[str, PropertySpec] = {}
    for name, raw in properties.items():
        if not isinstance(name, str) or not name.strip():
            raise SchemaCompatError(
                f"{label}: property names must be non-empty strings, got {name!r}"
            )
        parsed[name] = _parse_spec(f"{label}[{name!r}]", name, raw)
    return parsed


def _narrowing_issue(old: PropertySpec, new: PropertySpec) -> CompatIssue | None:
    lost = [t for t in old.types if not new.accepts(t)]
    if not lost:
        return None
    return CompatIssue(
        key=old.name,
        kind=TYPE_NARROWED,
        message=(
            f"property {old.name!r} no longer accepts {', '.join(lost)} "
            f"({'|'.join(old.types)} -> {'|'.join(new.types)})"
        ),
        old_types=old.types,
        new_types=new.types,
    )


def check_schema_compat(
    old: Mapping[str, Any], new: Mapping[str, Any]
) -> CompatReport:
    """Report backward-incompatible changes from ``old`` to ``new``."""
    old_specs = parse_property_map(old, label="old")
    new_specs = parse_property_map(new, label="new")
    issues: list[CompatIssue] = []
    for name, old_spec in old_specs.items():
        new_spec = new_specs.get(name)
        if new_spec is None:
            if old_spec.required:
                issues.append(
                    CompatIssue(
                        key=name,
                        kind=REMOVED_REQUIRED,
                        message=f"required property {name!r} was removed",
                        old_types=old_spec.types,
                        new_types=(),
                    )
                )
            continue
        narrowed = _narrowing_issue(old_spec, new_spec)
        if narrowed is not None:
            issues.append(narrowed)
    issues.sort(key=lambda issue: (issue.key, issue.kind))
    return CompatReport(tuple(issues))
