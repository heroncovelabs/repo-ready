"""Check backward compatibility between two JSON Schema property maps.

Pure standard library, no side effects.  :func:`check_schema_compat` compares
an old and a new ``properties`` map (property name -> property schema), plus
each side's ``required`` names, and reports the changes that break clients
written against the old schema:

``required_removed``
    A property that the old schema required is missing from the new map.
``type_narrowed``
    A kept property's ``type`` no longer accepts some type the old one did.
    A missing ``type`` accepts every type, and ``integer`` counts as covered
    by ``number``.

Removing an optional property or widening a type is compatible and is not
reported.  Issues are sorted by property name, then kind in
:data:`ISSUE_KINDS` order, so the result depends only on the inputs'
contents.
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

#: Kinds of issue, in the order they are reported for one property.
ISSUE_KINDS = ("required_removed", "type_narrowed")
_KIND_ORDER = {kind: index for index, kind in enumerate(ISSUE_KINDS)}

#: Type names accepted in a property's ``type`` keyword.
JSON_TYPES = frozenset({"array", "boolean", "integer", "null", "number", "object", "string"})


@dataclass(frozen=True)
class CompatIssue:
    """One backward-incompatible change to a property.

    ``old_types`` and ``new_types`` are the sorted declared types, or ``None``
    when the side does not restrict the type (or, for ``new_types`` of a
    removed property, when the property is gone).
    """

    kind: str
    key: str
    old_types: tuple[str, ...] | None
    new_types: tuple[str, ...] | None
    message: str


@dataclass(frozen=True)
class CompatReport:
    """The issues found by :func:`check_schema_compat`."""

    issues: tuple[CompatIssue, ...]

    @property
    def is_compatible(self) -> bool:
        return not self.issues


def _validate_properties(properties: object, label: str) -> dict[str, tuple[str, ...] | None]:
    if not isinstance(properties, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(properties).__name__}")
    types: dict[str, tuple[str, ...] | None] = {}
    for key, schema in properties.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{label} keys must be non-empty strings, got {key!r}")
        if not isinstance(schema, Mapping):
            raise TypeError(f"{label}[{key!r}] must be a mapping, got {type(schema).__name__}")
        types[key] = _validate_type(schema.get("type"), f"{label}[{key!r}].type")
    return types


def _validate_type(declared: object, label: str) -> tuple[str, ...] | None:
    if declared is None:
        return None
    names = [declared] if isinstance(declared, str) else declared
    if not isinstance(names, (list, tuple)) or not names:
        raise ValueError(f"{label} must be a type name or a non-empty list of type names, got {declared!r}")
    for name in names:
        if not isinstance(name, str) or name not in JSON_TYPES:
            raise ValueError(f"{label} has unknown type {name!r}; expected one of {sorted(JSON_TYPES)}")
    if len(set(names)) != len(names):
        raise ValueError(f"{label} lists a type more than once: {declared!r}")
    return tuple(sorted(names))


def _validate_required(required: object, properties: Mapping[str, object], label: str) -> frozenset[str]:
    if isinstance(required, (str, bytes)) or not isinstance(required, Iterable):
        raise TypeError(f"{label} must be an iterable of property names, got {type(required).__name__}")
    names = tuple(required)
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValueError(f"{label} entries must be non-empty strings, got {name!r}")
        if name not in properties:
            raise ValueError(f"{label} names {name!r}, which is not a declared property")
    return frozenset(names)


def _lost_types(old: tuple[str, ...] | None, new: tuple[str, ...] | None) -> list[str]:
    """Return the old types that ``new`` no longer accepts."""
    if new is None:
        return []
    accepted = sorted(JSON_TYPES) if old is None else old
    return [name for name in accepted if name not in new and not (name == "integer" and "number" in new)]


def check_schema_compat(
    old_properties: Mapping[str, Mapping[str, object]],
    new_properties: Mapping[str, Mapping[str, object]],
    *,
    old_required: Iterable[str] = (),
    new_required: Iterable[str] = (),
) -> CompatReport:
    """Report backward-incompatible changes from the old to the new property map.

    Args:
        old_properties: The old schema's ``properties`` map.
        new_properties: The new schema's ``properties`` map.
        old_required: Property names the old schema requires.
        new_required: Property names the new schema requires.

    Returns:
        A report whose ``issues`` are sorted by property name and kind.

    Raises:
        TypeError: When a map, a property schema or a required list has the
            wrong container type.
        ValueError: When a key, type name or required name is malformed, or a
            required name is not a declared property.
    """
    old_types = _validate_properties(old_properties, "old_properties")
    new_types = _validate_properties(new_properties, "new_properties")
    required = _validate_required(old_required, old_types, "old_required")
    _validate_required(new_required, new_types, "new_required")

    issues: list[CompatIssue] = []
    for key in sorted(required - new_types.keys()):
        issues.append(
            CompatIssue("required_removed", key, old_types[key], None, f"required property {key!r} was removed")
        )
    for key in sorted(old_types.keys() & new_types.keys()):
        lost = _lost_types(old_types[key], new_types[key])
        if lost:
            issues.append(
                CompatIssue(
                    "type_narrowed", key, old_types[key], new_types[key],
                    f"property {key!r} no longer accepts type {', '.join(lost)}",
                )
            )
    issues.sort(key=lambda issue: (issue.key, _KIND_ORDER[issue.kind]))
    return CompatReport(tuple(issues))
