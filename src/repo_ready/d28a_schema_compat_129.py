"""Check backward compatibility between two JSON schema property maps.

``check_schema_compat(old, new)`` compares the ``properties`` of an old and a
new schema and reports the changes that can break existing consumers:

* ``removed_required``: a property marked required in ``old`` is absent from
  ``new``.
* ``narrowed_type``: a property present in both maps accepts fewer JSON types
  in ``new`` than in ``old``.

A property map maps non-empty property names to property records.  A record
is a mapping that may carry:

* ``"type"``: a JSON schema type name or a non-empty list of distinct names
  (``array``, ``boolean``, ``integer``, ``null``, ``number``, ``object``,
  ``string``).  A record without ``"type"`` accepts every type.
* ``"required"``: a bool, ``False`` when omitted.

Other record keys (``description``, ``format``, ...) are ignored.  Because
every integer is a number, ``number`` covers ``integer``: changing a type from
``integer`` to ``number`` is widening, the reverse is narrowing.

Removing an optional property and adding properties are compatible changes.
Issues are ordered by ``(key, kind)`` so the result is deterministic.  The
module is pure: it never mutates its inputs and has no side effects.

Errors
------
``TypeError`` when a map or record is not a mapping, a property name is not a
string, ``"type"`` is neither a string nor a list/tuple of strings, or
``"required"`` is not a bool.  ``ValueError`` for an empty property name, an
empty type list, an unknown type name or a repeated type name.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "JSON_TYPES",
    "REMOVED_REQUIRED",
    "NARROWED_TYPE",
    "CompatIssue",
    "CompatReport",
    "check_schema_compat",
]

JSON_TYPES: frozenset[str] = frozenset(
    {"array", "boolean", "integer", "null", "number", "object", "string"}
)
REMOVED_REQUIRED = "removed_required"
NARROWED_TYPE = "narrowed_type"


@dataclass(frozen=True)
class CompatIssue:
    """One backward-incompatible change to a single property.

    ``old_types`` and ``new_types`` are the sorted accepted types; for a
    ``removed_required`` issue ``new_types`` is empty.
    """

    key: str
    kind: str
    old_types: tuple[str, ...]
    new_types: tuple[str, ...]
    message: str


@dataclass(frozen=True)
class CompatReport:
    """All incompatible changes found, ordered by ``(key, kind)``."""

    issues: tuple[CompatIssue, ...]

    @property
    def compatible(self) -> bool:
        """``True`` when no incompatible change was found."""
        return not self.issues


@dataclass(frozen=True)
class _Property:
    types: frozenset[str]
    required: bool


def check_schema_compat(
    old: Mapping[str, Mapping[str, Any]],
    new: Mapping[str, Mapping[str, Any]],
) -> CompatReport:
    """Return the backward-incompatible changes from ``old`` to ``new``.

    Raises:
        TypeError: a map, record, name, ``type`` or ``required`` value has
            the wrong type.
        ValueError: a property name is empty or a ``type`` value is invalid.
    """
    old_props = _parse_map(old, "old")
    new_props = _parse_map(new, "new")

    issues: list[CompatIssue] = []
    for key in sorted(old_props):
        before = old_props[key]
        after = new_props.get(key)
        old_types = tuple(sorted(before.types))
        if after is None:
            if before.required:
                issues.append(
                    CompatIssue(
                        key=key,
                        kind=REMOVED_REQUIRED,
                        old_types=old_types,
                        new_types=(),
                        message=f"required property {key!r} was removed",
                    )
                )
            continue
        lost = sorted(t for t in before.types if not _covered(t, after.types))
        if lost:
            issues.append(
                CompatIssue(
                    key=key,
                    kind=NARROWED_TYPE,
                    old_types=old_types,
                    new_types=tuple(sorted(after.types)),
                    message=(
                        f"property {key!r} no longer accepts type(s) "
                        f"{', '.join(lost)}"
                    ),
                )
            )
    return CompatReport(issues=tuple(issues))


def _covered(type_name: str, accepted: frozenset[str]) -> bool:
    return type_name in accepted or (type_name == "integer" and "number" in accepted)


def _parse_map(properties: Any, label: str) -> dict[str, _Property]:
    if not isinstance(properties, Mapping):
        raise TypeError(
            f"{label} must be a mapping of property records, "
            f"got {type(properties).__name__}"
        )
    parsed: dict[str, _Property] = {}
    for key, record in properties.items():
        if not isinstance(key, str):
            raise TypeError(
                f"{label} property names must be strings, got {type(key).__name__}"
            )
        if not key:
            raise ValueError(f"{label} property names must be non-empty")
        parsed[key] = _parse_record(record, f"{label}[{key!r}]")
    return parsed


def _parse_record(record: Any, where: str) -> _Property:
    if not isinstance(record, Mapping):
        raise TypeError(f"{where} must be a mapping, got {type(record).__name__}")
    required = record.get("required", False)
    if not isinstance(required, bool):
        raise TypeError(
            f"{where}['required'] must be a bool, got {type(required).__name__}"
        )
    if "type" not in record:
        return _Property(types=JSON_TYPES, required=required)
    return _Property(types=_parse_types(record["type"], where), required=required)


def _parse_types(value: Any, where: str) -> frozenset[str]:
    if isinstance(value, str):
        names: list[Any] = [value]
    elif isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"{where}['type'] must not be an empty list")
        names = list(value)
    else:
        raise TypeError(
            f"{where}['type'] must be a string or a list of strings, "
            f"got {type(value).__name__}"
        )
    for name in names:
        if not isinstance(name, str):
            raise TypeError(
                f"{where}['type'] entries must be strings, got {type(name).__name__}"
            )
        if name not in JSON_TYPES:
            raise ValueError(f"{where}['type'] has unknown JSON type {name!r}")
    if len(set(names)) != len(names):
        raise ValueError(f"{where}['type'] lists a type more than once")
    return frozenset(names)
