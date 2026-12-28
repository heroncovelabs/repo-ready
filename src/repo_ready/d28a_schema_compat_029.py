"""Backward-compatibility check between two JSON schema property maps (d28a-029).

``check_schema_compat`` compares an *old* and a *new* property map (the
``properties`` object of a JSON schema) and reports the changes that break
existing consumers:

* ``removed_required`` -- a key listed in the old ``required`` set is no longer
  present in the new property map.
* ``narrowed_type`` -- the new ``type`` of a property accepts a strict subset
  of the values the old ``type`` accepted.  ``integer`` is contained in
  ``number``.  A property that had a ``type`` constraint and no longer has one
  is a widening, not a narrowing.

Issues are returned sorted by ``(property, kind)`` so identical input always
produces identical output.  Inputs are validated strictly and malformed input
raises :class:`ValueError` (or :class:`TypeError` for wrong container types).
The module is pure: it uses only the standard library and has no side effects.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "JSON_TYPES",
    "KIND_NARROWED_TYPE",
    "KIND_REMOVED_REQUIRED",
    "CompatibilityIssue",
    "CompatibilityReport",
    "check_schema_compat",
]

KIND_REMOVED_REQUIRED = "removed_required"
KIND_NARROWED_TYPE = "narrowed_type"

JSON_TYPES: frozenset[str] = frozenset(
    {"array", "boolean", "integer", "null", "number", "object", "string"}
)


@dataclass(frozen=True)
class CompatibilityIssue:
    """A single backward-incompatible change."""

    kind: str
    property_name: str
    detail: str


@dataclass(frozen=True)
class CompatibilityReport:
    """Result of a compatibility check; ``compatible`` is True iff no issues."""

    issues: tuple[CompatibilityIssue, ...] = field(default=())

    @property
    def compatible(self) -> bool:
        return not self.issues


def _validate_name(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{where} must be a str, got {type(value).__name__}")
    if not value:
        raise ValueError(f"{where} must be a non-empty string")
    return value


def _validate_properties(props: Any, label: str) -> dict[str, Mapping[str, Any]]:
    if not isinstance(props, Mapping):
        raise TypeError(f"{label} properties must be a mapping, got {type(props).__name__}")
    result: dict[str, Mapping[str, Any]] = {}
    for name, schema in props.items():
        _validate_name(name, f"{label} property name")
        if not isinstance(schema, Mapping):
            raise TypeError(
                f"{label} property {name!r} schema must be a mapping, "
                f"got {type(schema).__name__}"
            )
        result[name] = schema
    return result


def _validate_required(required: Iterable[str], label: str) -> frozenset[str]:
    if isinstance(required, (str, bytes)) or not isinstance(required, Iterable):
        raise TypeError(f"{label} required must be an iterable of str, not {type(required).__name__}")
    names: list[str] = []
    for item in required:
        names.append(_validate_name(item, f"{label} required entry"))
    if len(set(names)) != len(names):
        duplicates = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"{label} required list has duplicate entries: {duplicates}")
    return frozenset(names)


def _type_set(schema: Mapping[str, Any], name: str, label: str) -> frozenset[str] | None:
    """Return the allowed JSON types, or None when the property is unconstrained."""
    if "type" not in schema:
        return None
    raw = schema["type"]
    if isinstance(raw, str):
        items: list[Any] = [raw]
    elif isinstance(raw, list):
        if not raw:
            raise ValueError(f"{label} property {name!r} has an empty type list")
        items = list(raw)
    else:
        raise TypeError(
            f"{label} property {name!r} type must be a str or list of str, "
            f"got {type(raw).__name__}"
        )
    types: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"{label} property {name!r} type entries must be str")
        if item not in JSON_TYPES:
            raise ValueError(f"{label} property {name!r} has unknown JSON type {item!r}")
        types.append(item)
    if len(set(types)) != len(types):
        raise ValueError(f"{label} property {name!r} has duplicate types")
    return frozenset(types)


def _accepts(types: frozenset[str], candidate: str) -> bool:
    """True if a value of JSON type ``candidate`` is accepted by ``types``."""
    if candidate in types:
        return True
    return candidate == "integer" and "number" in types


def check_schema_compat(
    old_properties: Mapping[str, Mapping[str, Any]],
    new_properties: Mapping[str, Mapping[str, Any]],
    old_required: Iterable[str] = (),
    *,
    new_required: Iterable[str] = (),
) -> CompatibilityReport:
    """Compare two property maps and report backward-incompatible changes.

    ``new_required`` is validated like ``old_required`` but does not affect the
    result: relaxing a requirement never breaks existing consumers.
    """
    old = _validate_properties(old_properties, "old")
    new = _validate_properties(new_properties, "new")
    old_req = _validate_required(old_required, "old")
    _validate_required(new_required, "new")

    issues: list[CompatibilityIssue] = []

    for name in sorted(old_req):
        if name not in new:
            issues.append(
                CompatibilityIssue(
                    KIND_REMOVED_REQUIRED,
                    name,
                    f"required property {name!r} was removed",
                )
            )

    old_types_all = {name: _type_set(schema, name, "old") for name, schema in old.items()}
    new_types_all = {name: _type_set(schema, name, "new") for name, schema in new.items()}

    for name in sorted(old):
        if name not in new:
            continue
        old_types = old_types_all[name]
        new_types = new_types_all[name]
        if old_types is None or new_types is None:
            if old_types is not None and new_types is None:
                continue  # constraint dropped: widening
            if old_types is None and new_types is not None:
                issues.append(
                    CompatibilityIssue(
                        KIND_NARROWED_TYPE,
                        name,
                        f"property {name!r} gained a type constraint {sorted(new_types)}",
                    )
                )
            continue
        lost = sorted(t for t in old_types if not _accepts(new_types, t))
        if lost:
            issues.append(
                CompatibilityIssue(
                    KIND_NARROWED_TYPE,
                    name,
                    f"property {name!r} type narrowed from {sorted(old_types)} "
                    f"to {sorted(new_types)} (no longer accepts {lost})",
                )
            )

    issues.sort(key=lambda i: (i.property_name, i.kind))
    return CompatibilityReport(issues=tuple(issues))
