"""Check backward compatibility between two JSON Schema property maps (variant d28a-019).

Pure standard library and side-effect free.  :func:`check_schema_compat`
compares the ``properties`` mapping of an older schema with that of a newer
one and reports two kinds of breaking change:

``removed_required``
    A key listed as required in the old schema is no longer declared in the
    new property map.
``narrowed_type``
    A key kept in both maps accepts fewer JSON types than before.  A property
    without ``type`` accepts every type, and ``integer`` counts as covered by
    ``number``.

Issues are sorted by key, then kind in :data:`ISSUE_KINDS` order, so the
result depends only on the inputs' contents.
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

#: Kinds of issue, in the order they are reported for one key.
ISSUE_KINDS = ("removed_required", "narrowed_type")
_KIND_ORDER = {kind: index for index, kind in enumerate(ISSUE_KINDS)}

#: Type names accepted in a property's ``type`` keyword.
JSON_TYPES = frozenset({"array", "boolean", "integer", "null", "number", "object", "string"})


@dataclass(frozen=True)
class CompatIssue:
    """One backward-incompatible change to a property.

    ``old_types`` and ``new_types`` are the sorted JSON types the property
    accepted before and after, ``None`` when unrestricted or absent.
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


def _validate_types(value: object, label: str) -> tuple[str, ...] | None:
    if value is None:
        return None
    names = [value] if isinstance(value, str) else value
    if not isinstance(names, list) or not names:
        raise TypeError(f"{label} must be a type name or a non-empty list of type names")
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"{label} entries must be strings, got {type(name).__name__}")
        if name not in JSON_TYPES:
            raise ValueError(f"{label} has unknown type {name!r}; expected one of {sorted(JSON_TYPES)}")
    return tuple(sorted(set(names)))


def _validate_properties(properties: object, label: str) -> dict[str, tuple[str, ...] | None]:
    if not isinstance(properties, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(properties).__name__}")
    types: dict[str, tuple[str, ...] | None] = {}
    for key, schema in properties.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{label} keys must be non-empty strings, got {key!r}")
        if not isinstance(schema, Mapping):
            raise TypeError(f"{label}[{key!r}] must be a mapping, got {type(schema).__name__}")
        types[key] = _validate_types(schema.get("type"), f"{label}[{key!r}].type")
    return types


def _validate_required(required: object, old_types: Mapping[str, object]) -> set[str]:
    if isinstance(required, (str, bytes)) or not isinstance(required, Iterable):
        raise TypeError(f"required must be an iterable of key names, got {type(required).__name__}")
    keys = set()
    for key in required:
        if not isinstance(key, str):
            raise TypeError(f"required entries must be strings, got {type(key).__name__}")
        if key not in old_types:
            raise ValueError(f"required key {key!r} is not declared in old_properties")
        keys.add(key)
    return keys


def _lost_types(old: tuple[str, ...] | None, new: tuple[str, ...] | None) -> tuple[str, ...]:
    """Return the types ``old`` accepts that ``new`` no longer does."""
    if new is None:
        return ()
    accepted = JSON_TYPES if old is None else old
    return tuple(
        sorted(name for name in accepted if name not in new and not (name == "integer" and "number" in new))
    )


def check_schema_compat(
    old_properties: Mapping[str, Mapping[str, object]],
    new_properties: Mapping[str, Mapping[str, object]],
    *,
    required: Iterable[str] = (),
) -> CompatReport:
    """Report backward-incompatible changes from ``old_properties`` to ``new_properties``.

    Args:
        old_properties: The older schema's ``properties``, mapping each key to
            its sub-schema.  Only the sub-schema's ``type`` is inspected.
        new_properties: The newer schema's ``properties``, in the same form.
        required: Keys the old schema lists as required; each must be
            declared in ``old_properties``.

    Returns:
        A report whose ``issues`` are sorted by key, then kind.

    Raises:
        TypeError: When an input or a sub-schema has the wrong shape.
        ValueError: When a key is empty, a type name is unknown, or a
            required key is not declared in ``old_properties``.
    """
    old_types = _validate_properties(old_properties, "old_properties")
    new_types = _validate_properties(new_properties, "new_properties")
    required_keys = _validate_required(required, old_types)

    issues: list[CompatIssue] = []
    for key in sorted(required_keys - set(new_types)):
        issues.append(
            CompatIssue("removed_required", key, old_types[key], None, f"required key {key!r} was removed")
        )
    for key in sorted(set(old_types) & set(new_types)):
        lost = _lost_types(old_types[key], new_types[key])
        if lost:
            issues.append(
                CompatIssue(
                    "narrowed_type", key, old_types[key], new_types[key],
                    f"key {key!r} no longer accepts type {', '.join(lost)}",
                )
            )
    issues.sort(key=lambda issue: (issue.key, _KIND_ORDER[issue.kind]))
    return CompatReport(tuple(issues))
