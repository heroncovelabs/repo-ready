"""Check backward compatibility between two JSON schema property maps.

``check_schema_compat(old, new)`` compares an old and a new property map, as
found under a JSON schema object's ``"properties"`` key, and reports the
changes that can break existing consumers.  It is pure and standard-library
only: results depend solely on the arguments, and inputs are never mutated.

Property maps
-------------
A property map is a mapping from non-empty property names to property specs.
A spec is a mapping that may carry:

* ``"type"``: a JSON type name (``"string"``, ``"number"``, ``"integer"``,
  ``"boolean"``, ``"object"``, ``"array"``, ``"null"``) or a non-empty list or
  tuple of distinct type names.  A spec without ``"type"`` accepts any type.
* ``"required"``: a boolean, ``False`` when absent.

Other spec keys are ignored.

Issues
------
* ``removed_required``: a property required in ``old`` is absent from ``new``.
* ``narrowed_type``: a property present in both maps accepts fewer types in
  ``new`` than in ``old``.  ``"integer"`` is covered by ``"number"``, so
  ``integer -> number`` widens while ``number -> integer`` narrows.

Removing an optional property and widening a type are compatible.  Issues are
ordered by ``(key, kind)``.

Errors
------
``TypeError`` for a non-mapping property map or spec, a non-string property
name, a ``"type"`` that is neither a string nor a list/tuple of strings, or a
non-boolean ``"required"``.  ``ValueError`` for an empty property name, an
unknown or duplicated type name, or an empty type list.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "JSON_TYPES",
    "NARROWED_TYPE",
    "REMOVED_REQUIRED",
    "CompatIssue",
    "CompatReport",
    "check_schema_compat",
]

JSON_TYPES: frozenset[str] = frozenset(
    {"string", "number", "integer", "boolean", "object", "array", "null"}
)
REMOVED_REQUIRED = "removed_required"
NARROWED_TYPE = "narrowed_type"


@dataclass(frozen=True)
class CompatIssue:
    """One backward-incompatible change to a single property."""

    kind: str
    key: str
    message: str
    old_types: tuple[str, ...]
    new_types: tuple[str, ...]


@dataclass(frozen=True)
class CompatReport:
    """The issues found when comparing two property maps."""

    issues: tuple[CompatIssue, ...]

    @property
    def compatible(self) -> bool:
        return not self.issues


@dataclass(frozen=True)
class _Property:
    types: frozenset[str]
    required: bool


def check_schema_compat(
    old: Mapping[str, Mapping[str, Any]],
    new: Mapping[str, Mapping[str, Any]],
) -> CompatReport:
    """Report the backward-incompatible changes from ``old`` to ``new``."""
    old_props = _parse_properties(old, "old")
    new_props = _parse_properties(new, "new")
    issues: list[CompatIssue] = []
    for key, before in old_props.items():
        after = new_props.get(key)
        if after is None:
            if before.required:
                issues.append(
                    CompatIssue(
                        kind=REMOVED_REQUIRED,
                        key=key,
                        message=f"required property {key!r} was removed",
                        old_types=_sorted(before.types),
                        new_types=(),
                    )
                )
            continue
        lost = {t for t in before.types if not _covered(t, after.types)}
        if lost:
            issues.append(
                CompatIssue(
                    kind=NARROWED_TYPE,
                    key=key,
                    message=(
                        f"property {key!r} no longer accepts type(s) "
                        f"{', '.join(_sorted(lost))}"
                    ),
                    old_types=_sorted(before.types),
                    new_types=_sorted(after.types),
                )
            )
    issues.sort(key=lambda issue: (issue.key, issue.kind))
    return CompatReport(issues=tuple(issues))


def _covered(type_name: str, accepted: frozenset[str]) -> bool:
    return type_name in accepted or (type_name == "integer" and "number" in accepted)


def _sorted(types: frozenset[str] | set[str]) -> tuple[str, ...]:
    return tuple(sorted(types))


def _parse_properties(properties: object, label: str) -> dict[str, _Property]:
    if not isinstance(properties, Mapping):
        raise TypeError(
            f"{label} properties must be a mapping, got {type(properties).__name__}"
        )
    parsed: dict[str, _Property] = {}
    for key, spec in properties.items():
        if not isinstance(key, str):
            raise TypeError(
                f"{label} property names must be strings, got {type(key).__name__}"
            )
        if not key:
            raise ValueError(f"{label} property names must not be empty")
        parsed[key] = _parse_spec(spec, f"{label} property {key!r}")
    return parsed


def _parse_spec(spec: object, where: str) -> _Property:
    if not isinstance(spec, Mapping):
        raise TypeError(f"{where} spec must be a mapping, got {type(spec).__name__}")
    required = spec.get("required", False)
    if not isinstance(required, bool):
        raise TypeError(
            f"{where} 'required' must be a bool, got {type(required).__name__}"
        )
    if "type" not in spec:
        return _Property(types=JSON_TYPES, required=required)
    return _Property(types=_parse_types(spec["type"], where), required=required)


def _parse_types(raw: object, where: str) -> frozenset[str]:
    if isinstance(raw, str):
        names = [raw]
    elif isinstance(raw, (list, tuple)):
        if not raw:
            raise ValueError(f"{where} 'type' list must not be empty")
        names = list(raw)
    else:
        raise TypeError(
            f"{where} 'type' must be a string or a list of strings, "
            f"got {type(raw).__name__}"
        )
    seen: set[str] = set()
    for name in names:
        if not isinstance(name, str):
            raise TypeError(
                f"{where} 'type' entries must be strings, got {type(name).__name__}"
            )
        if name not in JSON_TYPES:
            raise ValueError(f"{where} has unknown type {name!r}")
        if name in seen:
            raise ValueError(f"{where} lists type {name!r} more than once")
        seen.add(name)
    return frozenset(seen)
