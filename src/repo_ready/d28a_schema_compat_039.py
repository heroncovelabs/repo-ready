"""Check backward compatibility between two JSON schema property maps.

Pure standard library, no side effects.  A property map is a mapping of
property name to a property spec mapping with:

- ``type``: a JSON schema type name or a non-empty list of them, optional;
  a missing ``type`` means the property accepts any type;
- ``required``: whether the property must be present, optional, defaults to
  ``False``.

:func:`check_schema_compat` compares an ``old`` map with a ``new`` one and
reports a :class:`CompatIssue` for every change that can break consumers of
the old schema:

- ``removed_required``: a property required in ``old`` is absent from ``new``;
- ``narrowed_type``: ``new`` no longer accepts a type that ``old`` accepted.
  ``integer`` counts as accepted wherever ``number`` is.

Each property yields at most one issue and issues are ordered by property
name, so the output is deterministic regardless of input ordering.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "ISSUE_KINDS",
    "JSON_TYPES",
    "CompatIssue",
    "CompatReport",
    "SchemaCompatError",
    "check_schema_compat",
]

#: Type names allowed by JSON schema.
JSON_TYPES = frozenset({"array", "boolean", "integer", "null", "number", "object", "string"})

#: Issue kinds reported by :func:`check_schema_compat`.
ISSUE_KINDS = ("removed_required", "narrowed_type")

_KNOWN_SPEC_KEYS = frozenset({"type", "required"})


class SchemaCompatError(ValueError):
    """Raised when a property map is malformed."""


@dataclass(frozen=True)
class CompatIssue:
    """One backward-incompatible change to a property."""

    kind: str
    key: str
    detail: str


@dataclass(frozen=True)
class CompatReport:
    """All incompatibilities found between two property maps."""

    issues: tuple[CompatIssue, ...]

    @property
    def compatible(self) -> bool:
        return not self.issues


@dataclass(frozen=True)
class _Property:
    types: frozenset[str] | None
    required: bool


def check_schema_compat(old: Mapping[str, object], new: Mapping[str, object]) -> CompatReport:
    """Report changes in ``new`` that break consumers of ``old``.

    Raises :class:`SchemaCompatError` if either map is malformed.
    """
    old_props = _parse_map(old, "old")
    new_props = _parse_map(new, "new")
    issues: list[CompatIssue] = []
    for key in sorted(old_props):
        before = old_props[key]
        after = new_props.get(key)
        if after is None:
            if before.required:
                issues.append(
                    CompatIssue("removed_required", key, f"required property {key!r} was removed")
                )
            continue
        lost = _lost_types(before.types, after.types)
        if lost:
            issues.append(
                CompatIssue("narrowed_type", key, f"property {key!r} no longer accepts {lost}")
            )
    return CompatReport(tuple(issues))


def _lost_types(before: frozenset[str] | None, after: frozenset[str] | None) -> str:
    """Describe the types accepted ``before`` but not ``after``; empty if none."""
    if after is None:
        return ""
    if before is None:
        return "any type"
    accepted = after | {"integer"} if "number" in after else after
    return ", ".join(sorted(before - accepted))


def _parse_map(props: object, label: str) -> dict[str, _Property]:
    if not isinstance(props, Mapping):
        raise SchemaCompatError(f"{label}: property map must be a mapping, got {type(props).__name__}")
    parsed: dict[str, _Property] = {}
    for key, spec in props.items():
        if not isinstance(key, str) or not key.strip():
            raise SchemaCompatError(f"{label}: property names must be non-empty strings, got {key!r}")
        parsed[key] = _parse_spec(spec, f"{label}.{key}")
    return parsed


def _parse_spec(spec: object, where: str) -> _Property:
    if not isinstance(spec, Mapping):
        raise SchemaCompatError(f"{where}: property spec must be a mapping, got {type(spec).__name__}")
    unknown = sorted(str(k) for k in spec if k not in _KNOWN_SPEC_KEYS)
    if unknown:
        raise SchemaCompatError(f"{where}: unknown spec keys {unknown}")
    required = spec.get("required", False)
    if not isinstance(required, bool):
        raise SchemaCompatError(f"{where}.required: must be a bool, got {type(required).__name__}")
    return _Property(_parse_types(spec.get("type"), f"{where}.type"), required)


def _parse_types(raw: object, where: str) -> frozenset[str] | None:
    if raw is None:
        return None
    names = [raw] if isinstance(raw, str) else raw
    if not isinstance(names, list) or not names:
        raise SchemaCompatError(f"{where}: must be a type name or a non-empty list of them")
    for name in names:
        if not isinstance(name, str) or name not in JSON_TYPES:
            raise SchemaCompatError(f"{where}: unknown type {name!r}, expected one of {sorted(JSON_TYPES)}")
    if len(set(names)) != len(names):
        raise SchemaCompatError(f"{where}: duplicate type names in {names!r}")
    return frozenset(names)
