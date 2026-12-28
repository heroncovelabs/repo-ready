"""Backward-compatibility check between two JSON schema property maps (d28a-199).

Pure standard library, no I/O and no global state.  :func:`check_schema_compat`
compares an *old* and a *new* property map (``name -> sub-schema``) together
with the ``required`` key lists of each object and reports:

``required_key_removed`` (breaking)
    A key listed in the old ``required`` list is no longer declared in the new
    property map.
``type_narrowed`` (breaking)
    A property's ``type`` admits fewer values in the new schema than in the old
    one.  A missing ``type`` admits every JSON type, and ``integer`` is covered
    by ``number``.

Optional properties that disappear and properties that merely stop being
required are not reported.

Findings are sorted by property name, then by kind (``required_key_removed``
before ``type_narrowed``), so the report depends only on the inputs' contents.
Malformed input raises :class:`SchemaCompatInputError` with a message that
names the offending argument.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "FINDING_KINDS",
    "JSON_TYPES",
    "SchemaCompatFinding",
    "SchemaCompatInputError",
    "SchemaCompatReport",
    "check_schema_compat",
]

#: The JSON Schema primitive type names.
JSON_TYPES = frozenset(
    {"null", "boolean", "object", "array", "number", "string", "integer"}
)

#: Finding kinds, in the order they are reported for one property.
FINDING_KINDS = ("required_key_removed", "type_narrowed")

_KIND_ORDER = {kind: index for index, kind in enumerate(FINDING_KINDS)}


class SchemaCompatInputError(ValueError):
    """Raised when an argument is not a well-formed schema property map."""


@dataclass(frozen=True)
class SchemaCompatFinding:
    """One backward-incompatible change.

    ``property`` is the affected property name.  ``old`` and ``new`` describe
    the change: for ``type_narrowed`` they are the sorted type names before and
    after; for ``required_key_removed`` they are ``("required",)`` and
    ``("absent",)``.
    """

    kind: str
    property: str
    old: tuple[str, ...]
    new: tuple[str, ...]


@dataclass(frozen=True)
class SchemaCompatReport:
    """Result of :func:`check_schema_compat`."""

    findings: tuple[SchemaCompatFinding, ...]

    @property
    def is_compatible(self) -> bool:
        """True when no breaking change was found."""
        return not self.findings


def _check_property_map(value: object, arg: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise SchemaCompatInputError(
            f"{arg} must be a mapping of property name to schema, "
            f"got {type(value).__name__}"
        )
    for name, schema in value.items():
        if not isinstance(name, str):
            raise SchemaCompatInputError(
                f"{arg} keys must be str, got {type(name).__name__}: {name!r}"
            )
        if not isinstance(schema, Mapping):
            raise SchemaCompatInputError(
                f"{arg}[{name!r}] must be a mapping schema, "
                f"got {type(schema).__name__}"
            )
    return value


def _check_required(value: object, arg: str) -> frozenset[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise SchemaCompatInputError(
            f"{arg} must be a sequence of property names, got {type(value).__name__}"
        )
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            raise SchemaCompatInputError(
                f"{arg} entries must be str, got {type(item).__name__}: {item!r}"
            )
        if item in seen:
            raise SchemaCompatInputError(f"{arg} contains duplicate entry {item!r}")
        seen.add(item)
    return frozenset(seen)


def _type_set(schema: Mapping[str, object], name: str, arg: str) -> frozenset[str]:
    """Return the set of JSON types a sub-schema admits (missing type = all)."""
    if "type" not in schema:
        return JSON_TYPES
    raw = schema["type"]
    if isinstance(raw, str):
        members: list[object] = [raw]
    elif isinstance(raw, Sequence) and not isinstance(raw, bytes):
        members = list(raw)
    else:
        raise SchemaCompatInputError(
            f"{arg}[{name!r}].type must be a str or a list of str, "
            f"got {type(raw).__name__}"
        )
    if not members:
        raise SchemaCompatInputError(f"{arg}[{name!r}].type must not be empty")
    result: set[str] = set()
    for member in members:
        if not isinstance(member, str):
            raise SchemaCompatInputError(
                f"{arg}[{name!r}].type entries must be str, "
                f"got {type(member).__name__}: {member!r}"
            )
        if member not in JSON_TYPES:
            raise SchemaCompatInputError(
                f"{arg}[{name!r}].type has unknown JSON type {member!r}"
            )
        result.add(member)
    return frozenset(result)


def _admits(new_types: frozenset[str], old_type: str) -> bool:
    if old_type in new_types:
        return True
    return old_type == "integer" and "number" in new_types


def check_schema_compat(
    old_properties: Mapping[str, Mapping[str, object]],
    new_properties: Mapping[str, Mapping[str, object]],
    old_required: Sequence[str] = (),
    new_required: Sequence[str] = (),
) -> SchemaCompatReport:
    """Compare two property maps and report backward-incompatible changes.

    ``old_required`` and ``new_required`` are the ``required`` lists of the
    enclosing objects; ``new_required`` is validated but does not affect the
    result, because a key that is still declared stays compatible.

    Raises :class:`SchemaCompatInputError` for malformed arguments.
    """
    old_props = _check_property_map(old_properties, "old_properties")
    new_props = _check_property_map(new_properties, "new_properties")
    old_req = _check_required(old_required, "old_required")
    _check_required(new_required, "new_required")

    findings: list[SchemaCompatFinding] = []

    for key in sorted(old_req):
        if key not in new_props:
            findings.append(
                SchemaCompatFinding(
                    kind="required_key_removed",
                    property=key,
                    old=("required",),
                    new=("absent",),
                )
            )

    old_types_by_name = {
        name: _type_set(schema, name, "old_properties")
        for name, schema in old_props.items()
    }
    new_types_by_name = {
        name: _type_set(schema, name, "new_properties")
        for name, schema in new_props.items()
    }

    for name in sorted(old_props.keys() & new_props.keys()):
        old_types = old_types_by_name[name]
        new_types = new_types_by_name[name]
        if not all(_admits(new_types, t) for t in old_types):
            findings.append(
                SchemaCompatFinding(
                    kind="type_narrowed",
                    property=name,
                    old=tuple(sorted(old_types)),
                    new=tuple(sorted(new_types)),
                )
            )

    findings.sort(key=lambda f: (f.property, _KIND_ORDER[f.kind]))
    return SchemaCompatReport(findings=tuple(findings))
