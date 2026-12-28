"""Backward-compatibility check for two JSON schema property maps (variant d28a-109).

A schema is described as a mapping from property name to a record with:

* ``"type"`` - a JSON type name (``"string"``, ``"integer"``, ``"number"``,
  ``"boolean"``, ``"array"``, ``"object"``, ``"null"``) or a non-empty list of
  distinct such names;
* ``"required"`` - optional ``bool`` (defaults to ``False``).

:func:`check_schema_compat` compares an old and a new property map and reports
two kinds of breaking change:

* ``removed_required``: a property that was required in the old schema is
  absent from the new schema;
* ``narrowed_type``: the new schema accepts fewer values for a property than
  the old one did.  ``integer`` is a subset of ``number``, so changing
  ``number`` to ``integer`` is narrowing while the reverse is not.

Issues are returned sorted by property name, then kind, so output is
deterministic.  The module is pure: it uses only the standard library, has no
I/O and does not mutate its inputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "JSON_TYPES",
    "CompatIssue",
    "CompatReport",
    "PropertySpec",
    "check_schema_compat",
    "parse_property_map",
]

JSON_TYPES: frozenset[str] = frozenset(
    {"string", "integer", "number", "boolean", "array", "object", "null"}
)

IssueKind = Literal["removed_required", "narrowed_type"]
_KIND_ORDER: dict[str, int] = {"removed_required": 0, "narrowed_type": 1}


@dataclass(frozen=True)
class PropertySpec:
    """One property of a schema: its allowed JSON types and whether it is required."""

    name: str
    types: frozenset[str]
    required: bool = False


@dataclass(frozen=True)
class CompatIssue:
    """A single breaking change between the old and the new schema."""

    kind: IssueKind
    property: str
    detail: str


@dataclass(frozen=True)
class CompatReport:
    """Result of a compatibility check; ``issues`` is sorted deterministically."""

    issues: tuple[CompatIssue, ...]

    @property
    def is_compatible(self) -> bool:
        return not self.issues


def _parse_types(label: str, name: str, raw: Any) -> frozenset[str]:
    where = f"{label}: property {name!r}"
    if isinstance(raw, str):
        candidates: list[Any] = [raw]
    elif isinstance(raw, (list, tuple)):
        if not raw:
            raise ValueError(f"{where}: 'type' list must not be empty")
        candidates = list(raw)
    else:
        raise ValueError(
            f"{where}: 'type' must be a string or a list of strings, "
            f"got {type(raw).__name__}"
        )
    types: set[str] = set()
    for item in candidates:
        if not isinstance(item, str):
            raise ValueError(
                f"{where}: type names must be strings, got {type(item).__name__}"
            )
        if item not in JSON_TYPES:
            raise ValueError(f"{where}: unknown JSON type {item!r}")
        if item in types:
            raise ValueError(f"{where}: duplicate type {item!r}")
        types.add(item)
    return frozenset(types)


def parse_property_map(schema: Any, label: str = "schema") -> dict[str, PropertySpec]:
    """Validate a raw property map and convert it to :class:`PropertySpec` objects.

    Raises ``ValueError`` for a malformed map (non-mapping, non-string or empty
    property names, records that are not mappings, missing or invalid
    ``type``, non-bool ``required``, unknown keys).  ``label`` is used only in
    error messages.
    """
    if not isinstance(schema, Mapping):
        raise ValueError(f"{label} must be a mapping of property names, got {type(schema).__name__}")
    specs: dict[str, PropertySpec] = {}
    for name in schema:
        if not isinstance(name, str):
            raise ValueError(f"{label}: property names must be strings, got {type(name).__name__}")
        if not name:
            raise ValueError(f"{label}: property names must not be empty")
    for name in sorted(schema):
        record = schema[name]
        if not isinstance(record, Mapping):
            raise ValueError(f"{label}: property {name!r} must be a mapping, got {type(record).__name__}")
        unknown = set(record) - {"type", "required"}
        if unknown:
            raise ValueError(f"{label}: property {name!r} has unknown keys {sorted(map(str, unknown))}")
        if "type" not in record:
            raise ValueError(f"{label}: property {name!r} is missing 'type'")
        required = record.get("required", False)
        if not isinstance(required, bool):
            raise ValueError(f"{label}: property {name!r}: 'required' must be a bool")
        types = _parse_types(label, name, record["type"])
        specs[name] = PropertySpec(name=name, types=types, required=required)
    return specs


def _covered(old_type: str, new_types: frozenset[str]) -> bool:
    if old_type in new_types:
        return True
    # every integer is a number, so "number" in the new schema covers "integer"
    return old_type == "integer" and "number" in new_types


def check_schema_compat(old: Any, new: Any) -> CompatReport:
    """Compare two property maps and report breaking changes from ``old`` to ``new``.

    Both arguments are validated with :func:`parse_property_map` (errors are
    raised as ``ValueError``).  Empty maps are valid; comparing two empty maps
    yields a compatible report.
    """
    old_specs = parse_property_map(old, "old schema")
    new_specs = parse_property_map(new, "new schema")

    issues: list[CompatIssue] = []
    for name, old_spec in old_specs.items():
        new_spec = new_specs.get(name)
        if new_spec is None:
            if old_spec.required:
                issues.append(
                    CompatIssue(
                        kind="removed_required",
                        property=name,
                        detail=f"required property {name!r} was removed",
                    )
                )
            continue
        dropped = sorted(t for t in old_spec.types if not _covered(t, new_spec.types))
        if dropped:
            issues.append(
                CompatIssue(
                    kind="narrowed_type",
                    property=name,
                    detail=(
                        f"type of {name!r} narrowed from {sorted(old_spec.types)} "
                        f"to {sorted(new_spec.types)}; no longer accepts {dropped}"
                    ),
                )
            )

    issues.sort(key=lambda issue: (issue.property, _KIND_ORDER[issue.kind]))
    return CompatReport(issues=tuple(issues))
