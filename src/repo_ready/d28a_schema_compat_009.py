"""Backward-compatibility check between two JSON Schema property maps (d28a-009).

Pure standard library, no I/O and no global state.  :func:`check_schema_compat`
compares an old and a new ``properties`` mapping (plus the ``required`` key
lists that belong to each side) and reports two kinds of breaking change:

``required_key_removed`` (breaking)
    A key that was required in the old schema is no longer declared in the
    new property map.  Clients that always send or read it may break.
``type_narrowed`` (breaking)
    A key present on both sides accepts fewer JSON types in the new schema.
``type_widened`` (compatible)
    A key present on both sides accepts more JSON types in the new schema.

A property without ``type`` accepts every type.  ``integer`` is covered by
``number``.  Only the ``type`` keyword is inspected; other keywords are ignored.

Inputs are validated strictly: property maps must be mappings with string keys
and mapping values, ``required`` must be a list, tuple or set of strings (not a
bare string), and ``type`` must be a known type name or a non-empty list of
distinct known type names.  Violations raise :class:`TypeError` or
:class:`ValueError` naming the offending location.

Findings are sorted by property name, then by kind, so identical inputs always
produce identical output.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "BREAKING_FINDING_KINDS",
    "FINDING_KINDS",
    "JSON_TYPES",
    "SchemaCompatFinding",
    "SchemaCompatResult",
    "check_schema_compat",
]

#: Every JSON type name a ``type`` keyword may use.
JSON_TYPES = frozenset(
    {"null", "boolean", "integer", "number", "string", "array", "object"}
)

#: Finding kinds, in the order they are reported for one property.
FINDING_KINDS = ("required_key_removed", "type_narrowed", "type_widened")

#: Finding kinds that break backward compatibility.
BREAKING_FINDING_KINDS = frozenset({"required_key_removed", "type_narrowed"})

_KIND_ORDER = {kind: index for index, kind in enumerate(FINDING_KINDS)}


@dataclass(frozen=True)
class SchemaCompatFinding:
    """One change between the old and new schema.

    ``property`` is the affected key; ``kind`` is one of :data:`FINDING_KINDS`;
    ``detail`` is a human-readable explanation.
    """

    property: str
    kind: str
    detail: str

    @property
    def breaking(self) -> bool:
        """True when this finding breaks backward compatibility."""
        return self.kind in BREAKING_FINDING_KINDS


@dataclass(frozen=True)
class SchemaCompatResult:
    """Findings from one comparison, sorted by property then kind."""

    findings: tuple[SchemaCompatFinding, ...] = field(default_factory=tuple)

    @property
    def breaking(self) -> tuple[SchemaCompatFinding, ...]:
        """Only the findings that break backward compatibility."""
        return tuple(f for f in self.findings if f.breaking)

    @property
    def is_compatible(self) -> bool:
        """True when no breaking finding was reported."""
        return not self.breaking


def _validate_property_map(value: Any, label: str) -> dict[str, Mapping[str, Any]]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(value).__name__}")
    result: dict[str, Mapping[str, Any]] = {}
    for key, schema in value.items():
        if not isinstance(key, str):
            raise TypeError(
                f"{label} keys must be str, got {type(key).__name__}: {key!r}"
            )
        if not isinstance(schema, Mapping):
            raise TypeError(
                f"{label}[{key!r}] must be a mapping, got {type(schema).__name__}"
            )
        result[key] = schema
    return result


def _validate_required(value: Any, label: str) -> frozenset[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(
            f"{label} must be a list, tuple or set of str, got {type(value).__name__}"
        )
    names: set[str] = set()
    for index, name in enumerate(value):
        if not isinstance(name, str):
            raise TypeError(
                f"{label}[{index}] must be str, got {type(name).__name__}: {name!r}"
            )
        names.add(name)
    return frozenset(names)


def _allowed_types(schema: Mapping[str, Any], label: str) -> frozenset[str]:
    """Return the set of JSON types a property schema accepts."""
    if "type" not in schema:
        return JSON_TYPES
    declared = schema["type"]
    if isinstance(declared, str):
        names: list[Any] = [declared]
    elif isinstance(declared, (list, tuple)):
        if not declared:
            raise ValueError(f"{label}.type must not be an empty list")
        names = list(declared)
    else:
        raise TypeError(
            f"{label}.type must be a str or a list of str, "
            f"got {type(declared).__name__}"
        )
    seen: set[str] = set()
    for name in names:
        if not isinstance(name, str):
            raise TypeError(
                f"{label}.type entries must be str, got {type(name).__name__}: {name!r}"
            )
        if name not in JSON_TYPES:
            raise ValueError(
                f"{label}.type has unknown JSON type {name!r}; "
                f"expected one of {', '.join(sorted(JSON_TYPES))}"
            )
        if name in seen:
            raise ValueError(f"{label}.type lists {name!r} more than once")
        seen.add(name)
    return frozenset(seen)


def _covers(allowed: frozenset[str], needed: str) -> bool:
    """True when every value of type ``needed`` is accepted by ``allowed``."""
    if needed in allowed:
        return True
    return needed == "integer" and "number" in allowed


def _type_findings(
    name: str, old_types: frozenset[str], new_types: frozenset[str]
) -> list[SchemaCompatFinding]:
    findings: list[SchemaCompatFinding] = []
    lost = sorted(t for t in old_types if not _covers(new_types, t))
    gained = sorted(t for t in new_types if not _covers(old_types, t))
    if lost:
        findings.append(
            SchemaCompatFinding(
                property=name,
                kind="type_narrowed",
                detail=f"no longer accepts {', '.join(lost)}",
            )
        )
    if gained:
        findings.append(
            SchemaCompatFinding(
                property=name,
                kind="type_widened",
                detail=f"now also accepts {', '.join(gained)}",
            )
        )
    return findings


def check_schema_compat(
    old_properties: Mapping[str, Mapping[str, Any]],
    new_properties: Mapping[str, Mapping[str, Any]],
    old_required: Iterable[str] = (),
    new_required: Iterable[str] = (),
) -> SchemaCompatResult:
    """Compare two JSON Schema property maps for backward compatibility.

    ``old_required`` lists the keys required by the old schema.  ``new_required``
    is validated the same way and accepted for symmetry with the old side; it
    does not change the findings, because a newly required key that already
    existed is reported as breaking only through its removal or type change.

    Raises :class:`TypeError` or :class:`ValueError` on malformed input.
    """
    old_map = _validate_property_map(old_properties, "old_properties")
    new_map = _validate_property_map(new_properties, "new_properties")
    old_req = _validate_required(old_required, "old_required")
    _validate_required(new_required, "new_required")

    findings: list[SchemaCompatFinding] = []

    for name in sorted(old_req):
        if name not in new_map:
            findings.append(
                SchemaCompatFinding(
                    property=name,
                    kind="required_key_removed",
                    detail="was required and is no longer declared",
                )
            )

    # Validate every declared type, including keys present on only one side.
    old_types_by_name = {
        name: _allowed_types(schema, f"old_properties[{name!r}]")
        for name, schema in old_map.items()
    }
    new_types_by_name = {
        name: _allowed_types(schema, f"new_properties[{name!r}]")
        for name, schema in new_map.items()
    }
    for name in sorted(old_map.keys() & new_map.keys()):
        findings.extend(
            _type_findings(name, old_types_by_name[name], new_types_by_name[name])
        )

    findings.sort(key=lambda f: (f.property, _KIND_ORDER[f.kind]))
    return SchemaCompatResult(findings=tuple(findings))
