"""Backward-compatibility check between two JSON schema property maps.

A property map is a mapping from property name to a property spec such as
``{"type": "string", "required": True}``.  ``type`` may be a single JSON
Schema type name or a non-empty list of them; a missing ``type`` accepts any
type.  ``required`` defaults to ``False``.  Other spec keys (``description``,
``format``...) are ignored.

:func:`check_compat` compares an old map against a new one and reports:

* ``removed_required`` -- a property required by the old schema is gone;
* ``narrowed_type`` -- the new schema no longer accepts a type the old one
  accepted (``integer`` stays accepted when the new schema allows ``number``).

Issues are ordered by property name, then kind, so output is deterministic.
The module is pure: no I/O, no global state, stdlib only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

JSON_TYPES: frozenset[str] = frozenset(
    {"array", "boolean", "integer", "null", "number", "object", "string"}
)

REMOVED_REQUIRED = "removed_required"
NARROWED_TYPE = "narrowed_type"


class SchemaCompatError(ValueError):
    """Raised when a property map or property spec is malformed."""


@dataclass(frozen=True)
class PropertySpec:
    """Normalized property spec: accepted types and whether it is required."""

    types: frozenset[str]
    required: bool = False


@dataclass(frozen=True)
class CompatIssue:
    """One backward-incompatible change to a single property."""

    key: str
    kind: str
    detail: str


@dataclass(frozen=True)
class CompatReport:
    """Result of :func:`check_compat`; ``issues`` is sorted by key and kind."""

    issues: tuple[CompatIssue, ...]

    @property
    def compatible(self) -> bool:
        return not self.issues


def parse_property_map(properties: object, *, name: str = "schema") -> dict[str, PropertySpec]:
    """Validate ``properties`` and return it as normalized :class:`PropertySpec` values.

    Raises :class:`SchemaCompatError` naming the offending property when the
    map, a key, or a spec is malformed.
    """
    if not isinstance(properties, Mapping):
        raise SchemaCompatError(
            f"{name}: property map must be a mapping, got {type(properties).__name__}"
        )
    parsed: dict[str, PropertySpec] = {}
    for key, spec in properties.items():
        if not isinstance(key, str) or not key:
            raise SchemaCompatError(f"{name}: property names must be non-empty strings, got {key!r}")
        parsed[key] = _parse_spec(spec, f"{name}.{key}")
    return parsed


def check_compat(old: object, new: object) -> CompatReport:
    """Report backward-incompatible changes from the ``old`` to the ``new`` property map."""
    old_props = parse_property_map(old, name="old")
    new_props = parse_property_map(new, name="new")
    issues: list[CompatIssue] = []
    for key in sorted(old_props):
        old_spec = old_props[key]
        new_spec = new_props.get(key)
        if new_spec is None:
            if old_spec.required:
                issues.append(
                    CompatIssue(key, REMOVED_REQUIRED, f"required property {key!r} was removed")
                )
            continue
        lost = sorted(t for t in old_spec.types if not _accepts(new_spec.types, t))
        if lost:
            issues.append(
                CompatIssue(
                    key,
                    NARROWED_TYPE,
                    f"property {key!r} no longer accepts type(s): {', '.join(lost)}",
                )
            )
    return CompatReport(tuple(issues))


def _accepts(types: frozenset[str], type_name: str) -> bool:
    return type_name in types or (type_name == "integer" and "number" in types)


def _parse_spec(spec: object, where: str) -> PropertySpec:
    if not isinstance(spec, Mapping):
        raise SchemaCompatError(f"{where}: spec must be a mapping, got {type(spec).__name__}")
    required = spec.get("required", False)
    if not isinstance(required, bool):
        raise SchemaCompatError(f"{where}: 'required' must be a bool, got {type(required).__name__}")
    if "type" not in spec:
        return PropertySpec(JSON_TYPES, required)
    return PropertySpec(_parse_types(spec["type"], where), required)


def _parse_types(raw: object, where: str) -> frozenset[str]:
    if isinstance(raw, str):
        names = [raw]
    elif isinstance(raw, (list, tuple)):
        if not raw:
            raise SchemaCompatError(f"{where}: 'type' list must not be empty")
        names = list(raw)
    else:
        raise SchemaCompatError(
            f"{where}: 'type' must be a string or list of strings, got {type(raw).__name__}"
        )
    for type_name in names:
        if not isinstance(type_name, str) or type_name not in JSON_TYPES:
            raise SchemaCompatError(f"{where}: unknown JSON type {type_name!r}")
    if len(set(names)) != len(names):
        raise SchemaCompatError(f"{where}: 'type' list contains duplicates")
    return frozenset(names)
