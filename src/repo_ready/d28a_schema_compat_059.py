"""Check backward compatibility between two JSON schema property maps.

Pure standard library, no I/O and no side effects.  A *property map* is a
mapping from property name to a property schema mapping with:

- ``type`` (optional): a JSON type name or a non-empty list of them.  Allowed
  names are ``null``, ``boolean``, ``integer``, ``number``, ``string``,
  ``array`` and ``object``.  Absent means any type.
- ``required`` (optional): ``True`` if the property must be present.
  Defaults to ``False``.

:func:`check_schema_compat` compares an ``old`` map with a ``new`` map and
reports two kinds of breaking change:

- ``removed_required``: a property required in ``old`` is absent from ``new``;
- ``narrowed_type``: ``new`` accepts fewer values than ``old`` for a property
  present in both.  ``integer`` is a subtype of ``number``, so ``number`` to
  ``integer`` is a narrowing, while ``integer`` to ``number`` is not.

Issues are returned as a tuple sorted by property name, then kind, so the
output is deterministic.  Invalid input raises :class:`SchemaCompatError`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "JSON_TYPES",
    "ISSUE_KINDS",
    "SchemaCompatError",
    "SchemaIssue",
    "check_schema_compat",
]

JSON_TYPES: frozenset[str] = frozenset(
    {"null", "boolean", "integer", "number", "string", "array", "object"}
)

REMOVED_REQUIRED = "removed_required"
NARROWED_TYPE = "narrowed_type"
ISSUE_KINDS: tuple[str, ...] = (REMOVED_REQUIRED, NARROWED_TYPE)


class SchemaCompatError(ValueError):
    """Raised when a property map or one of its entries is malformed."""


@dataclass(frozen=True)
class SchemaIssue:
    """One backward-incompatible change to a property."""

    kind: str
    property: str
    detail: str


@dataclass(frozen=True)
class _PropertySpec:
    types: frozenset[str] | None  # None means any JSON type
    required: bool


def _parse_property(where: str, name: object, spec: object) -> tuple[str, _PropertySpec]:
    if not isinstance(name, str) or not name:
        raise SchemaCompatError(f"{where}: property names must be non-empty strings, got {name!r}")
    if not isinstance(spec, Mapping):
        raise SchemaCompatError(
            f"{where}: property {name!r} must be a mapping, got {type(spec).__name__}"
        )

    raw_type = spec.get("type")
    types: frozenset[str] | None
    if raw_type is None:
        types = None
    else:
        candidates = [raw_type] if isinstance(raw_type, str) else raw_type
        if not isinstance(candidates, list | tuple) or not candidates:
            raise SchemaCompatError(
                f"{where}: property {name!r} type must be a type name or a non-empty list of names"
            )
        for item in candidates:
            if not isinstance(item, str) or item not in JSON_TYPES:
                raise SchemaCompatError(
                    f"{where}: property {name!r} has unknown type {item!r}; "
                    f"expected one of {sorted(JSON_TYPES)}"
                )
        types = frozenset(candidates)

    required = spec.get("required", False)
    if not isinstance(required, bool):
        raise SchemaCompatError(
            f"{where}: property {name!r} 'required' must be a bool, got {type(required).__name__}"
        )
    return name, _PropertySpec(types=types, required=required)


def _parse_map(where: str, props: object) -> dict[str, _PropertySpec]:
    if not isinstance(props, Mapping):
        raise SchemaCompatError(f"{where} must be a mapping, got {type(props).__name__}")
    parsed: dict[str, _PropertySpec] = {}
    for name, spec in props.items():
        key, value = _parse_property(where, name, spec)
        parsed[key] = value
    return parsed


def _accepts(new_types: frozenset[str] | None, old_type: str) -> bool:
    """Return True if every value of ``old_type`` is accepted by ``new_types``."""
    if new_types is None:
        return True
    if old_type in new_types:
        return True
    return old_type == "integer" and "number" in new_types


def _narrowing_detail(old: frozenset[str] | None, new: frozenset[str] | None) -> str | None:
    if new is None:
        return None
    if old is None:
        return f"type narrowed from any to {_fmt(new)}"
    lost = sorted(t for t in old if not _accepts(new, t))
    if not lost:
        return None
    return f"type narrowed from {_fmt(old)} to {_fmt(new)} (no longer allows {', '.join(lost)})"


def _fmt(types: frozenset[str]) -> str:
    return "[" + ", ".join(sorted(types)) + "]"


def check_schema_compat(
    old: Mapping[str, Mapping[str, object]],
    new: Mapping[str, Mapping[str, object]],
) -> tuple[SchemaIssue, ...]:
    """Return the backward-incompatible changes from ``old`` to ``new``.

    Both arguments are property maps (see module docstring).  Empty maps are
    valid and yield no issues.  Raises :class:`SchemaCompatError` if either map
    or any entry in it is malformed.
    """
    old_props = _parse_map("old", old)
    new_props = _parse_map("new", new)

    issues: list[SchemaIssue] = []
    for name, before in old_props.items():
        after = new_props.get(name)
        if after is None:
            if before.required:
                issues.append(
                    SchemaIssue(
                        kind=REMOVED_REQUIRED,
                        property=name,
                        detail="required property removed",
                    )
                )
            continue
        narrowing = _narrowing_detail(before.types, after.types)
        if narrowing is not None:
            issues.append(SchemaIssue(kind=NARROWED_TYPE, property=name, detail=narrowing))

    issues.sort(key=lambda issue: (issue.property, issue.kind))
    return tuple(issues)
