"""Check backward compatibility between two JSON Schema property maps.

Pure standard library and free of side effects.  A *property map* maps each
property name to a spec mapping such as ``{"type": "string", "required":
True}``:

``type``
    A JSON Schema type name or a non-empty list of distinct type names.
    When absent the property accepts every type.
``required``
    Optional boolean, ``False`` by default.

Other keys in a spec (``description``, ``format``, ...) are ignored.

:func:`check_schema_compat` reports two kinds of breaking change:

``required_removed``
    A property that was required in the old map is missing from the new map.
``type_narrowed``
    A property kept in both maps accepts fewer types than before.
    ``integer`` counts as covered by ``number``.

Findings are sorted by property name, then kind, so the report depends only
on the contents of the inputs.  Malformed input raises :class:`ValueError`
(or :class:`TypeError` for non-mapping containers) naming the offending
side and property.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "FINDING_KINDS",
    "JSON_TYPES",
    "CompatFinding",
    "CompatReport",
    "check_schema_compat",
]

#: Type names accepted in a property's ``type``.
JSON_TYPES = frozenset(
    {"array", "boolean", "integer", "null", "number", "object", "string"}
)

#: Kinds of finding, in the order they are reported for one property.
FINDING_KINDS = ("required_removed", "type_narrowed")
_KIND_ORDER = {kind: index for index, kind in enumerate(FINDING_KINDS)}


@dataclass(frozen=True)
class CompatFinding:
    """One backward-incompatible change to a property."""

    name: str
    kind: str
    lost_types: tuple[str, ...] = ()

    @property
    def message(self) -> str:
        if self.kind == "required_removed":
            return f"required property {self.name!r} was removed"
        return f"property {self.name!r} no longer accepts: {', '.join(self.lost_types)}"


@dataclass(frozen=True)
class CompatReport:
    """All findings from comparing an old and a new property map."""

    findings: tuple[CompatFinding, ...]

    @property
    def compatible(self) -> bool:
        return not self.findings


@dataclass(frozen=True)
class _Property:
    types: frozenset[str] | None
    required: bool


def _parse_types(raw: object, where: str) -> frozenset[str]:
    names = [raw] if isinstance(raw, str) else raw
    if not isinstance(names, (list, tuple)) or not names:
        raise ValueError(f"{where}: 'type' must be a type name or a non-empty list")
    for name in names:
        if not isinstance(name, str) or name not in JSON_TYPES:
            raise ValueError(f"{where}: unknown type {name!r}")
    if len(set(names)) != len(names):
        raise ValueError(f"{where}: duplicate entries in 'type'")
    return frozenset(names)


def _parse_map(raw: object, side: str) -> dict[str, _Property]:
    if not isinstance(raw, Mapping):
        raise TypeError(f"{side} property map must be a mapping, got {type(raw).__name__}")
    parsed: dict[str, _Property] = {}
    for name, spec in raw.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{side}: property names must be non-empty strings, got {name!r}")
        where = f"{side} property {name!r}"
        if not isinstance(spec, Mapping):
            raise ValueError(f"{where}: spec must be a mapping, got {type(spec).__name__}")
        required = spec.get("required", False)
        if not isinstance(required, bool):
            raise ValueError(f"{where}: 'required' must be a boolean, got {required!r}")
        types = _parse_types(spec["type"], where) if "type" in spec else None
        parsed[name] = _Property(types=types, required=required)
    return parsed


def _lost_types(old: frozenset[str] | None, new: frozenset[str] | None) -> tuple[str, ...]:
    if new is None:
        return ()
    covered = new | {"integer"} if "number" in new else new
    return tuple(sorted((JSON_TYPES if old is None else old) - covered))


def check_schema_compat(
    old: Mapping[str, Mapping[str, object]],
    new: Mapping[str, Mapping[str, object]],
) -> CompatReport:
    """Return the backward-incompatible changes from ``old`` to ``new``."""
    old_props = _parse_map(old, "old")
    new_props = _parse_map(new, "new")
    findings: list[CompatFinding] = []
    for name, before in old_props.items():
        after = new_props.get(name)
        if after is None:
            if before.required:
                findings.append(CompatFinding(name, "required_removed"))
            continue
        lost = _lost_types(before.types, after.types)
        if lost:
            findings.append(CompatFinding(name, "type_narrowed", lost))
    findings.sort(key=lambda f: (f.name, _KIND_ORDER[f.kind]))
    return CompatReport(findings=tuple(findings))
