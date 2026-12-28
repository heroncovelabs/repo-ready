"""Check backward compatibility of two JSON Schema objects.

Pure standard library, no I/O.  :func:`check_schema_compat` compares an older
and a newer schema object and returns a sorted tuple of :class:`SchemaIssue`
records for the two breaking changes it knows about:

``required_key_removed``
    A property listed in the old ``required`` array no longer exists among the
    new ``properties``.
``type_narrowed``
    A property kept its name but the new ``type`` accepts fewer values than the
    old one.  A missing ``type`` accepts every JSON type, and ``integer`` is
    covered by ``number``.

The comparison recurses into properties present on both sides.  Paths use the
form ``#/properties/user/properties/name`` and the output is ordered by path,
then by kind, so it depends only on the contents of the schemas.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["ISSUE_KINDS", "JSON_TYPES", "SchemaIssue", "check_schema_compat"]

#: The seven JSON Schema primitive type names.
JSON_TYPES = frozenset({"null", "boolean", "integer", "number", "string", "array", "object"})

#: Issue kinds, in the order they are reported for one path.
ISSUE_KINDS = ("required_key_removed", "type_narrowed")
_KIND_ORDER = {kind: index for index, kind in enumerate(ISSUE_KINDS)}


@dataclass(frozen=True)
class SchemaIssue:
    """One backward-incompatible change found between two schemas."""

    path: str
    kind: str
    message: str


def check_schema_compat(old: Mapping[str, Any], new: Mapping[str, Any]) -> tuple[SchemaIssue, ...]:
    """Return the breaking changes going from schema ``old`` to schema ``new``.

    Raises ``TypeError`` if either argument is not a mapping, and ``ValueError``
    if a schema has a malformed ``properties``, ``required`` or ``type`` value.
    """
    _require_mapping(old, "old")
    _require_mapping(new, "new")
    issues: list[SchemaIssue] = []
    _compare(old, new, "#", issues)
    return tuple(sorted(issues, key=lambda i: (i.path, _KIND_ORDER[i.kind], i.message)))


def _compare(old: Mapping[str, Any], new: Mapping[str, Any], path: str, issues: list[SchemaIssue]) -> None:
    old_props = _properties(old, path, "old")
    new_props = _properties(new, path, "new")
    for key in _required(old, path, "old"):
        if key not in new_props:
            issues.append(
                SchemaIssue(path, "required_key_removed", f"required property {key!r} was removed")
            )
    for name in sorted(old_props.keys() & new_props.keys()):
        child = f"{path}/properties/{name}"
        old_schema, new_schema = old_props[name], new_props[name]
        old_types = _type_set(old_schema, child, "old")
        new_types = _type_set(new_schema, child, "new")
        # ``integer`` is a subset of ``number``, so a ``number`` type covers it.
        new_covered = new_types | {"integer"} if "number" in new_types else new_types
        if old_types - new_covered:
            issues.append(
                SchemaIssue(
                    child,
                    "type_narrowed",
                    f"type narrowed from {sorted(old_types)} to {sorted(new_types)}",
                )
            )
        _compare(old_schema, new_schema, child, issues)


def _require_mapping(value: Any, label: str) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} schema must be a mapping, got {type(value).__name__}")


def _properties(schema: Mapping[str, Any], path: str, label: str) -> dict[str, Mapping[str, Any]]:
    raw = schema.get("properties", {})
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} 'properties' at {path} must be a mapping")
    props: dict[str, Mapping[str, Any]] = {}
    for name, sub in raw.items():
        if not isinstance(name, str):
            raise ValueError(f"{label} property name at {path} must be a string, got {name!r}")
        if not isinstance(sub, Mapping):
            raise ValueError(f"{label} property {name!r} at {path} must be a mapping")
        props[name] = sub
    return props


def _required(schema: Mapping[str, Any], path: str, label: str) -> list[str]:
    raw = schema.get("required", [])
    if not isinstance(raw, (list, tuple)) or not all(isinstance(item, str) for item in raw):
        raise ValueError(f"{label} 'required' at {path} must be a list of strings")
    return sorted(set(raw))


def _type_set(schema: Mapping[str, Any], path: str, label: str) -> frozenset[str]:
    if "type" not in schema:
        return JSON_TYPES
    raw = schema["type"]
    names = [raw] if isinstance(raw, str) else raw
    if not isinstance(names, (list, tuple)) or not names:
        raise ValueError(f"{label} 'type' at {path} must be a non-empty string or list of strings")
    for name in names:
        if not isinstance(name, str) or name not in JSON_TYPES:
            raise ValueError(f"{label} 'type' at {path} has unknown type {name!r}")
    return frozenset(names)
