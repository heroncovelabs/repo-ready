"""Check backward compatibility between two JSON object schemas.

Pure standard library, no I/O and no side effects.  The public entry point is
:func:`check_schema_compat`, which takes an *old* and a *new* JSON object
schema, each a mapping with:

- ``properties``: mapping of property name to a property schema mapping,
  optional (defaults to no properties);
- ``required``: sequence of property names that must be present, optional
  (defaults to none).

Each property schema may carry a ``type`` that is either one JSON type name or
a non-empty list of distinct JSON type names.

Two kinds of breaking change are reported as :class:`SchemaFinding`:

- ``removed_required``: a property required by the old schema is absent from
  the new schema's ``properties``;
- ``narrowed_type``: the new property accepts fewer values than the old one.
  ``number`` covers ``integer``; a property with no ``type`` accepts any value.

Findings are sorted by property name, then kind, so output is deterministic.
Malformed input raises :class:`TypeError` (wrong container or element type) or
:class:`ValueError` (invalid value such as an unknown type name).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

__all__ = [
    "JSON_TYPES",
    "FindingKind",
    "SchemaFinding",
    "check_schema_compat",
]

FindingKind = Literal["removed_required", "narrowed_type"]

JSON_TYPES: Final[frozenset[str]] = frozenset(
    {"array", "boolean", "integer", "null", "number", "object", "string"}
)

_KIND_ORDER: Final[dict[str, int]] = {"removed_required": 0, "narrowed_type": 1}


@dataclass(frozen=True, slots=True)
class SchemaFinding:
    """One backward-incompatible change to a property."""

    kind: FindingKind
    property: str
    detail: str


def check_schema_compat(
    old: Mapping[str, Any], new: Mapping[str, Any]
) -> tuple[SchemaFinding, ...]:
    """Return the backward-incompatible changes from ``old`` to ``new``.

    An empty tuple means no breaking change was detected.  Inputs are not
    modified.
    """
    old_props, old_required = _read_schema(old, "old")
    new_props, _ = _read_schema(new, "new")

    old_types = {n: _declared_types(p, "old", n) for n, p in sorted(old_props.items())}
    new_types = {n: _declared_types(p, "new", n) for n, p in sorted(new_props.items())}

    findings: list[SchemaFinding] = []
    for name in sorted(old_required):
        if name not in new_props:
            findings.append(
                SchemaFinding(
                    kind="removed_required",
                    property=name,
                    detail=f"required property {name!r} was removed",
                )
            )

    for name in sorted(old_props.keys() & new_props.keys()):
        before = old_types[name]
        after = new_types[name]
        if _narrowed(before, after):
            findings.append(
                SchemaFinding(
                    kind="narrowed_type",
                    property=name,
                    detail=(
                        f"type narrowed for {name!r}: "
                        f"{_describe(before)} -> {_describe(after)}"
                    ),
                )
            )

    findings.sort(key=lambda f: (f.property, _KIND_ORDER[f.kind]))
    return tuple(findings)


def _read_schema(schema: Any, label: str) -> tuple[dict[str, Any], frozenset[str]]:
    if not isinstance(schema, Mapping):
        raise TypeError(f"{label} schema must be a mapping, got {type(schema).__name__}")

    props_raw = schema.get("properties", {})
    if not isinstance(props_raw, Mapping):
        raise TypeError(
            f"{label} schema 'properties' must be a mapping, "
            f"got {type(props_raw).__name__}"
        )
    props: dict[str, Any] = {}
    for name, prop in props_raw.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{label} schema property names must be non-empty strings")
        if not isinstance(prop, Mapping):
            raise TypeError(
                f"{label} schema property {name!r} must be a mapping, "
                f"got {type(prop).__name__}"
            )
        props[name] = prop

    required_raw = schema.get("required", ())
    if isinstance(required_raw, (str, bytes)) or not isinstance(required_raw, Sequence):
        raise TypeError(
            f"{label} schema 'required' must be a list of names, "
            f"got {type(required_raw).__name__}"
        )
    required: set[str] = set()
    for item in required_raw:
        if not isinstance(item, str) or not item:
            raise ValueError(f"{label} schema 'required' entries must be non-empty strings")
        if item in required:
            raise ValueError(f"{label} schema 'required' lists {item!r} more than once")
        required.add(item)
    return props, frozenset(required)


def _declared_types(prop: Mapping[str, Any], label: str, name: str) -> frozenset[str] | None:
    """Return the allowed JSON types, or ``None`` when the property is untyped."""
    if "type" not in prop:
        return None
    raw = prop["type"]
    if isinstance(raw, str):
        items: list[Any] = [raw]
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        items = list(raw)
        if not items:
            raise ValueError(f"{label} schema type for {name!r} must not be empty")
    else:
        raise TypeError(
            f"{label} schema type for {name!r} must be a string or list of strings, "
            f"got {type(raw).__name__}"
        )

    types: set[str] = set()
    for item in items:
        if not isinstance(item, str):
            raise TypeError(
                f"{label} schema type for {name!r} entries must be strings, "
                f"got {type(item).__name__}"
            )
        if item not in JSON_TYPES:
            raise ValueError(f"{label} schema type for {name!r} is unknown: {item!r}")
        if item in types:
            raise ValueError(f"{label} schema type for {name!r} repeats {item!r}")
        types.add(item)
    return frozenset(types)


def _covers(allowed: frozenset[str], wanted: str) -> bool:
    if wanted in allowed:
        return True
    return wanted == "integer" and "number" in allowed


def _narrowed(old: frozenset[str] | None, new: frozenset[str] | None) -> bool:
    """True when ``new`` rejects some value that ``old`` accepted."""
    if new is None:
        return False  # new accepts anything: never narrower
    if old is None:
        return True  # old accepted anything, new restricts it
    return any(not _covers(new, t) for t in old)


def _describe(types: frozenset[str] | None) -> str:
    if types is None:
        return "any"
    return "|".join(sorted(types))
