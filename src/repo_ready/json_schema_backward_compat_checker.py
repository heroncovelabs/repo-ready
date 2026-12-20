"""Compare two JSON Schemas and classify each change as breaking or compatible.

Pure standard library.  :func:`checkJsonSchemaCompat` walks an older and a
newer schema side by side and returns a :class:`SchemaCompatReport` holding
one :class:`SchemaCompatFinding` per change plus a :class:`SchemaCompatSummary`.

A change is *breaking* when data or clients written against the old schema
may stop working with the new one, and *compatible* otherwise:

``property_removed`` (breaking)
    A property declared under ``properties`` is gone.
``property_renamed`` (breaking)
    A property is gone and a new property with an identical sub-schema
    appeared in the same object.  Reported instead of a removal and an
    addition.  Candidates are paired in name order.
``property_added`` (compatible)
    A new optional property.  If it is also required, ``required_added``
    is reported for it as well.
``required_added`` (breaking) / ``required_removed`` (compatible)
    A kept property joined or left the ``required`` list.
``type_narrowed`` (breaking) / ``type_widened`` (compatible)
    The ``type`` set lost or gained members.  A missing ``type`` accepts
    every type, and ``integer`` counts as covered by ``number``.
``enum_narrowed`` (breaking) / ``enum_widened`` (compatible)
    ``enum`` lost or gained values, or was introduced or dropped.
``constraint_tightened`` (breaking) / ``constraint_relaxed`` (compatible)
    A bound (``minimum``, ``maxLength``, ...) moved inward or outward, or was
    added or removed; ``pattern``, ``const``, ``multipleOf`` or
    ``uniqueItems`` was added, changed or removed; ``additionalProperties``
    became or stopped being ``false``; or a boolean sub-schema changed.

The walk recurses into kept ``properties``, schema-valued ``items`` and
schema-valued ``additionalProperties``.  ``$ref`` and the combinators
(``allOf``, ``anyOf``, ...) are not resolved.  Bounds with non-numeric
values (such as draft-4 boolean ``exclusiveMinimum``) are ignored.

Each finding's ``path`` is a JSON Pointer fragment into the old schema such
as ``#/properties/user/properties/name``.  Findings are sorted by path, then
kind in :data:`CHANGE_KINDS` order, then keyword, so the result depends only
on the schemas' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "SchemaCompatFinding",
    "SchemaCompatReport",
    "SchemaCompatSummary",
    "checkJsonSchemaCompat",
]

#: Kinds of change, in the order they are reported for one path.
CHANGE_KINDS = (
    "property_removed",
    "property_renamed",
    "property_added",
    "required_added",
    "required_removed",
    "type_narrowed",
    "type_widened",
    "enum_narrowed",
    "enum_widened",
    "constraint_tightened",
    "constraint_relaxed",
)
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

#: Kinds that break backward compatibility.
BREAKING_KINDS = frozenset(
    {
        "property_removed",
        "property_renamed",
        "required_added",
        "type_narrowed",
        "enum_narrowed",
        "constraint_tightened",
    }
)

_LOWER_BOUNDS = ("minimum", "exclusiveMinimum", "minLength", "minItems", "minProperties")
_UPPER_BOUNDS = ("maximum", "exclusiveMaximum", "maxLength", "maxItems", "maxProperties")
_EXACT_KEYWORDS = ("pattern", "const")


@dataclass(frozen=True)
class SchemaCompatFinding:
    """One change between two schemas.

    ``keyword`` is the schema keyword involved (``properties``, ``required``,
    ``type``, ``maxLength``, ...).  ``old`` and ``new`` are the keyword's
    values before and after, ``None`` when absent; for ``property_renamed``
    they are the old and new property names.
    """

    kind: str
    path: str
    keyword: str
    breaking: bool
    old: object
    new: object
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SchemaCompatSummary:
    """Counts of breaking and compatible findings."""

    breaking: int
    compatible: int

    @property
    def total(self) -> int:
        return self.breaking + self.compatible

    @property
    def is_backward_compatible(self) -> bool:
        return self.breaking == 0

    def to_dict(self) -> dict[str, object]:
        return {
            "breaking": self.breaking,
            "compatible": self.compatible,
            "total": self.total,
            "is_backward_compatible": self.is_backward_compatible,
        }


@dataclass(frozen=True)
class SchemaCompatReport:
    """The findings of :func:`checkJsonSchemaCompat` and their summary."""

    findings: tuple[SchemaCompatFinding, ...]
    summary: SchemaCompatSummary

    def to_dict(self) -> dict[str, object]:
        return {
            "findings": [finding.to_dict() for finding in self.findings],
            "summary": self.summary.to_dict(),
        }


def _load(schema: object, label: str) -> Mapping | bool:
    if isinstance(schema, (str, bytes, bytearray)):
        try:
            schema = json.loads(schema)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(schema, (Mapping, bool)):
        raise TypeError(f"{label} must be a JSON object or boolean, got {type(schema).__name__}")
    return schema


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _child(path: str, *tokens: str) -> str:
    for token in tokens:
        path += "/" + token.replace("~", "~0").replace("/", "~1")
    return path


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _types(schema: Mapping) -> set[str] | None:
    declared = schema.get("type")
    if declared is None:
        return None
    if isinstance(declared, str):
        return {declared}
    return {str(name) for name in declared}


def _uncovered(types: set[str], others: set[str]) -> list[str]:
    """Return the members of ``types`` that ``others`` does not accept."""
    return sorted(
        name for name in types if name not in others and not (name == "integer" and "number" in others)
    )


class _Checker:
    def __init__(self) -> None:
        self.findings: list[SchemaCompatFinding] = []

    def add(self, kind: str, path: str, keyword: str, old: object, new: object, message: str) -> None:
        self.findings.append(
            SchemaCompatFinding(kind, path, keyword, kind in BREAKING_KINDS, old, new, message)
        )

    def compare(self, old: Mapping | bool, new: Mapping | bool, path: str) -> None:
        if old is True:
            old = {}
        if new is True:
            new = {}
        if old == new:
            return
        if new is False:
            self.add("constraint_tightened", path, "schema", old, False, f"{path} now rejects every value")
            return
        if old is False:
            self.add("constraint_relaxed", path, "schema", False, new, f"{path} no longer rejects every value")
            return
        self.compare_types(old, new, path)
        self.compare_enum(old, new, path)
        self.compare_bounds(old, new, path)
        self.compare_exact(old, new, path)
        self.compare_multiple_of(old, new, path)
        self.compare_unique_items(old, new, path)
        self.compare_properties(old, new, path)
        self.compare_additional_properties(old, new, path)
        old_items, new_items = old.get("items"), new.get("items")
        if isinstance(old_items, (Mapping, bool)) and isinstance(new_items, (Mapping, bool)):
            self.compare(old_items, new_items, _child(path, "items"))

    def compare_types(self, old: Mapping, new: Mapping, path: str) -> None:
        old_types, new_types = _types(old), _types(new)
        if old_types == new_types:
            return
        if new_types is None:
            self.add("type_widened", path, "type", old.get("type"), None, f"{path} no longer restricts its type")
            return
        if old_types is None:
            self.add(
                "type_narrowed", path, "type", None, new.get("type"),
                f"{path} is now restricted to type {sorted(new_types)}",
            )
            return
        lost = _uncovered(old_types, new_types)
        gained = _uncovered(new_types, old_types)
        if lost:
            self.add("type_narrowed", path, "type", old.get("type"), new.get("type"), f"{path} no longer accepts type {lost}")
        if gained:
            self.add("type_widened", path, "type", old.get("type"), new.get("type"), f"{path} now accepts type {gained}")

    def compare_enum(self, old: Mapping, new: Mapping, path: str) -> None:
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is None and new_enum is None:
            return
        if new_enum is None:
            self.add("enum_widened", path, "enum", old_enum, None, f"{path} no longer restricts values to an enum")
            return
        if old_enum is None:
            self.add("enum_narrowed", path, "enum", None, new_enum, f"{path} is now restricted to an enum")
            return
        old_values = {_canonical(value) for value in old_enum}
        new_values = {_canonical(value) for value in new_enum}
        if old_values - new_values:
            removed = sorted(old_values - new_values)
            self.add("enum_narrowed", path, "enum", old_enum, new_enum, f"{path} enum dropped {', '.join(removed)}")
        if new_values - old_values:
            added = sorted(new_values - old_values)
            self.add("enum_widened", path, "enum", old_enum, new_enum, f"{path} enum added {', '.join(added)}")

    def compare_bounds(self, old: Mapping, new: Mapping, path: str) -> None:
        for keyword in (*_LOWER_BOUNDS, *_UPPER_BOUNDS):
            before, after = old.get(keyword), new.get(keyword)
            if before == after or not all(v is None or _is_number(v) for v in (before, after)):
                continue
            if before is None:
                tightened = True
            elif after is None:
                tightened = False
            else:
                tightened = after > before if keyword in _LOWER_BOUNDS else after < before
            kind = "constraint_tightened" if tightened else "constraint_relaxed"
            self.add(kind, path, keyword, before, after, f"{path} {keyword} changed from {before} to {after}")

    def compare_exact(self, old: Mapping, new: Mapping, path: str) -> None:
        for keyword in _EXACT_KEYWORDS:
            if keyword not in old and keyword not in new:
                continue
            before, after = old.get(keyword), new.get(keyword)
            if keyword in old and keyword in new and _canonical(before) == _canonical(after):
                continue
            if keyword not in new:
                self.add("constraint_relaxed", path, keyword, before, None, f"{path} {keyword} was removed")
            else:
                self.add(
                    "constraint_tightened", path, keyword, before, after,
                    f"{path} {keyword} changed from {_canonical(before)} to {_canonical(after)}",
                )

    def compare_multiple_of(self, old: Mapping, new: Mapping, path: str) -> None:
        before, after = old.get("multipleOf"), new.get("multipleOf")
        if before == after or not all(v is None or _is_number(v) for v in (before, after)):
            return
        if after is None:
            tightened = False
        elif before is None or after == 0:
            tightened = True
        else:
            # Every multiple of ``before`` stays valid only if ``after`` divides it.
            tightened = before % after != 0
        kind = "constraint_tightened" if tightened else "constraint_relaxed"
        self.add(kind, path, "multipleOf", before, after, f"{path} multipleOf changed from {before} to {after}")

    def compare_unique_items(self, old: Mapping, new: Mapping, path: str) -> None:
        before, after = old.get("uniqueItems") is True, new.get("uniqueItems") is True
        if before == after:
            return
        kind = "constraint_tightened" if after else "constraint_relaxed"
        state = "now" if after else "no longer"
        self.add(kind, path, "uniqueItems", before, after, f"{path} {state} requires unique items")

    def compare_additional_properties(self, old: Mapping, new: Mapping, path: str) -> None:
        before, after = old.get("additionalProperties", True), new.get("additionalProperties", True)
        if isinstance(before, (Mapping, bool)) and isinstance(after, (Mapping, bool)):
            self.compare(before, after, _child(path, "additionalProperties"))

    def compare_properties(self, old: Mapping, new: Mapping, path: str) -> None:
        old_properties = old.get("properties") or {}
        new_properties = new.get("properties") or {}
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())

        removed = sorted(set(old_properties) - set(new_properties))
        added = sorted(set(new_properties) - set(old_properties))
        renamed: dict[str, str] = {}
        for old_name in removed:
            signature = _canonical(old_properties[old_name])
            for new_name in added:
                if new_name not in renamed.values() and _canonical(new_properties[new_name]) == signature:
                    renamed[old_name] = new_name
                    break

        for old_name in removed:
            property_path = _child(path, "properties", old_name)
            if old_name in renamed:
                new_name = renamed[old_name]
                self.add(
                    "property_renamed", property_path, "properties", old_name, new_name,
                    f"{property_path} was renamed to {new_name!r}",
                )
            else:
                self.add("property_removed", property_path, "properties", old_name, None, f"{property_path} was removed")

        renamed_from = {new_name: old_name for old_name, new_name in renamed.items()}
        for new_name in added:
            if new_name not in renamed_from:
                property_path = _child(path, "properties", new_name)
                self.add("property_added", property_path, "properties", None, new_name, f"{property_path} was added")

        for name in sorted(new_required - old_required):
            if renamed_from.get(name) in old_required:
                continue
            property_path = _child(path, "properties", name)
            self.add("required_added", property_path, "required", False, True, f"{property_path} is now required")
        for name in sorted(old_required - new_required):
            if name in removed:
                continue
            property_path = _child(path, "properties", name)
            self.add("required_removed", property_path, "required", True, False, f"{property_path} is no longer required")

        for name in sorted(set(old_properties) & set(new_properties)):
            old_schema, new_schema = old_properties[name], new_properties[name]
            if isinstance(old_schema, (Mapping, bool)) and isinstance(new_schema, (Mapping, bool)):
                self.compare(old_schema, new_schema, _child(path, "properties", name))


def _sort_key(finding: SchemaCompatFinding) -> tuple:
    return (finding.path, _KIND_ORDER[finding.kind], finding.keyword)


def checkJsonSchemaCompat(oldSchema: object, newSchema: object) -> SchemaCompatReport:
    """Classify the changes from ``oldSchema`` to ``newSchema``.

    Args:
        oldSchema: The older schema, as a mapping, a boolean or JSON text.
        newSchema: The newer schema, in the same forms.

    Returns:
        A report whose ``findings`` are sorted by path, kind and keyword and
        whose ``summary`` counts breaking and compatible findings.  No
        findings means the schemas are equivalent for this checker.

    Raises:
        TypeError: When a schema is not a JSON object or boolean.
        ValueError: When a schema is given as text that is not valid JSON.
    """
    old = _load(oldSchema, "oldSchema")
    new = _load(newSchema, "newSchema")
    checker = _Checker()
    checker.compare(old, new, "#")
    findings = tuple(sorted(checker.findings, key=_sort_key))
    breaking = sum(finding.breaking for finding in findings)
    return SchemaCompatReport(findings, SchemaCompatSummary(breaking, len(findings) - breaking))
