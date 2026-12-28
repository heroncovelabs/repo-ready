"""Check backward compatibility between two JSON Schema property maps.

:func:`check_schema_compat` compares an *old* and a *new* property map and
returns a :class:`CompatReport` listing every breaking change.  A property
map is a mapping of property name to property spec, where a spec is a
mapping with two recognised keys:

``type`` (optional)
    A JSON Schema type name or a non-empty list of distinct type names.  A
    missing ``type`` accepts every type.
``required`` (optional, default ``False``)
    Whether the property must be present.

Other spec keys (``description``, ``format``, ...) are ignored.  Two kinds
of issue are reported:

``removed_required``
    A property required in the old map is absent from the new map.
``narrowed_type``
    A property present in both maps accepts fewer types in the new map.
    ``integer`` counts as covered by ``number``.

Malformed input raises :class:`SchemaCompatError` with a message naming the
offending property.  Issues are sorted by property name, then kind in
:data:`ISSUE_KINDS` order, so the report depends only on the inputs.  Only
the Python standard library is used and inputs are never mutated.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ISSUE_KINDS",
    "JSON_TYPES",
    "CompatIssue",
    "CompatReport",
    "SchemaCompatError",
    "check_schema_compat",
]

REMOVED_REQUIRED = "removed_required"
NARROWED_TYPE = "narrowed_type"
#: Issue kinds, in the order they are reported for one property.
ISSUE_KINDS = (REMOVED_REQUIRED, NARROWED_TYPE)

#: Type names allowed in a property's ``type``.
JSON_TYPES = frozenset(
    {"array", "boolean", "integer", "null", "number", "object", "string"}
)


class SchemaCompatError(ValueError):
    """Raised when a property map or property spec is malformed."""


@dataclass(frozen=True)
class CompatIssue:
    """One breaking change for a single property.

    ``old_types`` and ``new_types`` are sorted type names; an empty tuple
    means the side accepts every type (or, for a removed property, that the
    new side does not declare it at all).
    """

    key: str
    kind: str
    old_types: tuple[str, ...]
    new_types: tuple[str, ...]
    message: str


@dataclass(frozen=True)
class CompatReport:
    """All breaking changes between two property maps, in sorted order."""

    issues: tuple[CompatIssue, ...]

    @property
    def compatible(self) -> bool:
        return not self.issues


@dataclass(frozen=True)
class _Property:
    types: frozenset[str] | None  # ``None`` accepts every type.
    required: bool


def _parse_types(key: str, side: str, raw: Any) -> frozenset[str]:
    names = [raw] if isinstance(raw, str) else raw
    if not isinstance(names, list) or not names:
        raise SchemaCompatError(
            f"{side} property {key!r}: 'type' must be a string or a non-empty list"
        )
    for name in names:
        if not isinstance(name, str) or name not in JSON_TYPES:
            raise SchemaCompatError(
                f"{side} property {key!r}: unknown type {name!r}"
            )
    if len(set(names)) != len(names):
        raise SchemaCompatError(f"{side} property {key!r}: duplicate type names")
    return frozenset(names)


def _parse_map(side: str, properties: Any) -> dict[str, _Property]:
    if not isinstance(properties, Mapping):
        raise SchemaCompatError(
            f"{side} properties must be a mapping, got {type(properties).__name__}"
        )
    parsed: dict[str, _Property] = {}
    for key, spec in properties.items():
        if not isinstance(key, str) or not key:
            raise SchemaCompatError(
                f"{side} property names must be non-empty strings, got {key!r}"
            )
        if not isinstance(spec, Mapping):
            raise SchemaCompatError(
                f"{side} property {key!r}: spec must be a mapping, "
                f"got {type(spec).__name__}"
            )
        required = spec.get("required", False)
        if not isinstance(required, bool):
            raise SchemaCompatError(
                f"{side} property {key!r}: 'required' must be a boolean"
            )
        types = _parse_types(key, side, spec["type"]) if "type" in spec else None
        parsed[key] = _Property(types=types, required=required)
    return parsed


def _covers(new_types: frozenset[str], old_type: str) -> bool:
    return old_type in new_types or (old_type == "integer" and "number" in new_types)


def _type_names(types: frozenset[str] | None) -> tuple[str, ...]:
    return () if types is None else tuple(sorted(types))


def _describe(types: frozenset[str] | None) -> str:
    return "any" if types is None else "|".join(sorted(types))


def check_schema_compat(
    old_properties: Mapping[str, Mapping[str, Any]],
    new_properties: Mapping[str, Mapping[str, Any]],
) -> CompatReport:
    """Return the breaking changes going from ``old_properties`` to ``new_properties``."""
    old = _parse_map("old", old_properties)
    new = _parse_map("new", new_properties)
    issues: list[CompatIssue] = []
    for key in sorted(old):
        before = old[key]
        after = new.get(key)
        if after is None:
            if before.required:
                issues.append(
                    CompatIssue(
                        key=key,
                        kind=REMOVED_REQUIRED,
                        old_types=_type_names(before.types),
                        new_types=(),
                        message=f"required property {key!r} was removed",
                    )
                )
            continue
        if after.types is None:
            continue
        if before.types is None or not all(
            _covers(after.types, name) for name in before.types
        ):
            issues.append(
                CompatIssue(
                    key=key,
                    kind=NARROWED_TYPE,
                    old_types=_type_names(before.types),
                    new_types=_type_names(after.types),
                    message=(
                        f"property {key!r} type narrowed from "
                        f"{_describe(before.types)} to {_describe(after.types)}"
                    ),
                )
            )
    return CompatReport(issues=tuple(issues))
