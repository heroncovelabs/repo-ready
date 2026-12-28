"""Check backward compatibility between two JSON Schema property maps.

Pure standard library and free of side effects.  A *property map* is the
value of a schema's ``properties`` keyword: a mapping from property name to
that property's sub-schema.  :func:`check_schema_compat` compares an old and
a new property map, together with each side's ``required`` names, and
reports the changes that can break clients written against the old schema:

``required_removed``
    A property that the old schema required is no longer declared.
``type_narrowed``
    A property kept in both maps no longer accepts some of its old types.
    A missing ``type`` accepts every type, and ``integer`` counts as covered
    by ``number``.

Issues are sorted by property name and then kind, so the result depends only
on the inputs' contents.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "ISSUE_KINDS",
    "JSON_TYPES",
    "CompatIssue",
    "CompatReport",
    "check_schema_compat",
]

#: Issue kinds, in the order they are reported for one property.
ISSUE_KINDS = ("required_removed", "type_narrowed")
_KIND_ORDER = {kind: index for index, kind in enumerate(ISSUE_KINDS)}

#: The type names JSON Schema defines.
JSON_TYPES = frozenset({"array", "boolean", "integer", "null", "number", "object", "string"})


@dataclass(frozen=True)
class CompatIssue:
    """One backward-incompatible change to a property.

    ``old_types`` and ``new_types`` are the sorted type names the property
    accepted before and after; an empty tuple means the side does not
    restrict the type (or, for ``required_removed``, the property is gone).
    """

    kind: str
    name: str
    old_types: tuple[str, ...]
    new_types: tuple[str, ...]
    message: str


@dataclass(frozen=True)
class CompatReport:
    """The issues found by :func:`check_schema_compat`."""

    issues: tuple[CompatIssue, ...]

    @property
    def is_compatible(self) -> bool:
        return not self.issues


def _validate_properties(properties: object, label: str) -> dict[str, frozenset[str] | None]:
    """Return each property's accepted type names, ``None`` meaning any type."""
    if not isinstance(properties, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(properties).__name__}")
    types: dict[str, frozenset[str] | None] = {}
    for name, schema in properties.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{label} keys must be non-empty strings, got {name!r}")
        if not isinstance(schema, Mapping):
            raise TypeError(f"{label}[{name!r}] must be a mapping, got {type(schema).__name__}")
        types[name] = _validate_type(schema.get("type"), f"{label}[{name!r}]['type']")
    return types


def _validate_type(declared: object, label: str) -> frozenset[str] | None:
    if declared is None:
        return None
    names = [declared] if isinstance(declared, str) else declared
    if not isinstance(names, list) or not names:
        raise ValueError(f"{label} must be a type name or a non-empty list of type names")
    for name in names:
        if not isinstance(name, str) or name not in JSON_TYPES:
            raise ValueError(f"{label} has unknown type {name!r}; expected one of {sorted(JSON_TYPES)}")
    if len(set(names)) != len(names):
        raise ValueError(f"{label} lists a type more than once")
    return frozenset(names)


def _validate_required(required: object, properties: Mapping[str, object], label: str) -> frozenset[str]:
    if isinstance(required, (str, bytes)) or not isinstance(required, Iterable):
        raise TypeError(f"{label} must be a collection of property names, got {type(required).__name__}")
    names = list(required)
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"{label} entries must be strings, got {name!r}")
    for name in sorted(names):
        if name not in properties:
            raise ValueError(f"{label} names undeclared property {name!r}")
    return frozenset(names)


def _uncovered(types: frozenset[str], others: frozenset[str]) -> list[str]:
    """Return the members of ``types`` that ``others`` does not accept."""
    return sorted(
        name for name in types if name not in others and not (name == "integer" and "number" in others)
    )


def _as_tuple(types: frozenset[str] | None) -> tuple[str, ...]:
    return tuple(sorted(types or ()))


def check_schema_compat(
    old_properties: Mapping[str, Mapping[str, object]],
    new_properties: Mapping[str, Mapping[str, object]],
    *,
    old_required: Iterable[str] = (),
    new_required: Iterable[str] = (),
) -> CompatReport:
    """Report the breaking changes from ``old_properties`` to ``new_properties``.

    Args:
        old_properties: The old schema's ``properties`` map.
        new_properties: The new schema's ``properties`` map.
        old_required: Property names the old schema requires.
        new_required: Property names the new schema requires.

    Returns:
        A report whose ``issues`` are sorted by property name and kind.

    Raises:
        TypeError: When a map, sub-schema or ``required`` collection has the
            wrong type.
        ValueError: When a property name is empty, a ``type`` is malformed or
            unknown, or a ``required`` name is not declared in its map.
    """
    old_types = _validate_properties(old_properties, "old_properties")
    new_types = _validate_properties(new_properties, "new_properties")
    required = _validate_required(old_required, old_types, "old_required")
    _validate_required(new_required, new_types, "new_required")

    issues: list[CompatIssue] = []
    for name in sorted(required - new_types.keys()):
        issues.append(
            CompatIssue(
                "required_removed", name, _as_tuple(old_types[name]), (),
                f"required property {name!r} was removed",
            )
        )
    for name in sorted(old_types.keys() & new_types.keys()):
        before, after = old_types[name], new_types[name]
        if after is None:
            continue
        lost = _uncovered(JSON_TYPES, after) if before is None else _uncovered(before, after)
        if lost:
            issues.append(
                CompatIssue(
                    "type_narrowed", name, _as_tuple(before), _as_tuple(after),
                    f"property {name!r} no longer accepts type {', '.join(lost)}",
                )
            )
    issues.sort(key=lambda issue: (issue.name, _KIND_ORDER[issue.kind]))
    return CompatReport(tuple(issues))
