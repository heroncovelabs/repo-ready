"""Check two JSON object schemas for two kinds of backward-incompatible change.

This is a narrow, Graded gate: it reports only

``required_field_added``
    A name joined ``required``, so data that omits it is now rejected.
``type_narrowed``
    A schema no longer accepts a JSON type it accepted before.  A missing
    ``type`` accepts every type, ``number`` covers ``integer``, and a ``false``
    schema (including ``additionalProperties: false``) accepts no type.

The walk covers ``properties``, ``additionalProperties`` and single-schema
``items``.  A property removed from ``properties`` is compared with the new
``additionalProperties``.  A new optional property is treated as compatible
unless the old schema already required that name or gave
``additionalProperties`` its own schema.

Keywords such as ``$ref`` and ``anyOf`` are not evaluated.  When one of them
changes, its location is listed in ``unchecked`` and the status is ``REVIEW``
instead of ``PASS``.  Other constraints (``enum``, bounds, ``pattern`` and so
on) are outside the scope of this check.

Only the two supplied schemas are read, so the rules are the same for a public
repo and a private repo.  Standard library only; output is deterministic.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "SchemaCompatFinding",
    "SchemaCompatReport",
    "check_schema_compat",
    "render_text",
]

_ALL_TYPES = frozenset({"array", "boolean", "integer", "null", "number", "object", "string"})

_UNEVALUATED = (
    "$defs",
    "$dynamicRef",
    "$ref",
    "allOf",
    "anyOf",
    "definitions",
    "dependencies",
    "dependentRequired",
    "dependentSchemas",
    "else",
    "if",
    "not",
    "oneOf",
    "patternProperties",
    "prefixItems",
    "propertyNames",
    "then",
    "unevaluatedItems",
    "unevaluatedProperties",
)


@dataclass(frozen=True)
class SchemaCompatFinding:
    """One backward-incompatible change.

    ``path`` is a JSON Pointer fragment such as ``#/properties/id``.
    """

    kind: str
    path: str
    message: str


@dataclass(frozen=True)
class SchemaCompatReport:
    """Sorted findings plus the locations that could not be evaluated."""

    findings: tuple[SchemaCompatFinding, ...]
    unchecked: tuple[str, ...]

    @property
    def status(self) -> str:
        """``FAIL`` for any finding, else ``REVIEW`` if unchecked, else ``PASS``."""
        if self.findings:
            return "FAIL"
        return "REVIEW" if self.unchecked else "PASS"

    @property
    def is_backward_compatible(self) -> bool:
        return self.status == "PASS"

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "is_backward_compatible": self.is_backward_compatible,
            "findings": [asdict(finding) for finding in self.findings],
            "unchecked": list(self.unchecked),
        }


def _child(path: str, *tokens: str) -> str:
    for token in tokens:
        path += "/" + token.replace("~", "~0").replace("/", "~1")
    return path


def _schema(value: object, path: str) -> Mapping:
    """Normalise a sub-schema; ``true`` is ``{}`` and ``false`` has no types."""
    if value is True:
        return {}
    if value is False:
        return {"type": []}
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a schema object or boolean")
    return value


def _types(value: object, schema: Mapping, path: str) -> frozenset[str]:
    if value is False:
        return frozenset()
    if "type" not in schema:
        return _ALL_TYPES
    declared = schema["type"]
    names = [declared] if isinstance(declared, str) else declared
    if (
        not isinstance(names, (list, tuple))
        or not names
        or not all(isinstance(name, str) and name in _ALL_TYPES for name in names)
    ):
        raise ValueError(f"{path} has an invalid 'type'")
    return frozenset(names)


def _required(schema: Mapping, path: str) -> set[str]:
    names = schema.get("required", [])
    if not isinstance(names, (list, tuple)) or not all(isinstance(name, str) for name in names):
        raise ValueError(f"{path} 'required' must be a list of strings")
    return set(names)


def _properties(schema: Mapping, path: str) -> Mapping:
    properties = schema.get("properties", {})
    if not isinstance(properties, Mapping):
        raise ValueError(f"{path} 'properties' must be an object")
    for name, value in properties.items():
        _schema(value, _child(path, "properties", name))
    return properties


def _compare(
    old_value: object,
    new_value: object,
    path: str,
    findings: list[SchemaCompatFinding],
    unchecked: list[str],
) -> None:
    old, new = _schema(old_value, path), _schema(new_value, path)
    if not new:
        return  # The new schema accepts everything, so nothing can be narrowed.
    old_types = _types(old_value, old, path)
    new_types = _types(new_value, new, path)

    lost = sorted(
        name for name in old_types - new_types if not (name == "integer" and "number" in new_types)
    )
    if lost:
        message = f"{path} no longer accepts type: {', '.join(lost)}"
        findings.append(SchemaCompatFinding("type_narrowed", path, message))
    if not old_types or not new_types:
        return

    for keyword in _UNEVALUATED:
        if (keyword in old or keyword in new) and (
            keyword not in old
            or keyword not in new
            or json.dumps(old[keyword], sort_keys=True) != json.dumps(new[keyword], sort_keys=True)
        ):
            unchecked.append(_child(path, keyword))

    # Object and array keywords only matter if both versions accept that type.
    if "object" in old_types and "object" in new_types:
        _compare_object(old, new, path, findings, unchecked)
    if "array" in old_types and "array" in new_types:
        old_items, new_items = old.get("items", True), new.get("items", True)
        if isinstance(old_items, (list, tuple)) or isinstance(new_items, (list, tuple)):
            # Positional (tuple) items are not evaluated.
            if old_items != new_items:
                unchecked.append(_child(path, "items"))
        else:
            _compare(old_items, new_items, _child(path, "items"), findings, unchecked)


def _compare_object(
    old: Mapping,
    new: Mapping,
    path: str,
    findings: list[SchemaCompatFinding],
    unchecked: list[str],
) -> None:
    old_required, new_required = _required(old, path), _required(new, path)
    for name in new_required - old_required:
        field = _child(path, "properties", name)
        findings.append(SchemaCompatFinding("required_field_added", field, f"{field} is now required"))

    old_properties, new_properties = _properties(old, path), _properties(new, path)
    old_extra = old.get("additionalProperties", True)
    new_extra = new.get("additionalProperties", True)
    for name in set(old_properties) | set(new_properties):
        if name in old_properties:
            before = old_properties[name]
        elif isinstance(old_extra, Mapping) or old_extra is False or name in old_required:
            before = old_extra
        else:
            continue
        after = new_properties[name] if name in new_properties else new_extra
        _compare(before, after, _child(path, "properties", name), findings, unchecked)

    _compare(old_extra, new_extra, _child(path, "additionalProperties"), findings, unchecked)


def _load(schema: object, label: str) -> Mapping:
    if isinstance(schema, str):
        try:
            schema = json.loads(schema)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(schema, Mapping):
        raise TypeError(f"{label} must be a JSON object, got {type(schema).__name__}")
    return schema


def check_schema_compat(old_schema: object, new_schema: object) -> SchemaCompatReport:
    """Report required field additions and type narrowing from old to new.

    Each schema is a mapping or JSON text holding an object.

    Raises:
        TypeError: When a schema is not a JSON object.
        ValueError: When text is not valid JSON, or ``type``, ``required``,
            ``properties`` or a sub-schema that is walked is malformed.
    """
    findings: list[SchemaCompatFinding] = []
    unchecked: list[str] = []
    _compare(_load(old_schema, "old_schema"), _load(new_schema, "new_schema"), "#", findings, unchecked)
    return SchemaCompatReport(
        tuple(sorted(findings, key=lambda item: (item.path, item.kind))),
        tuple(sorted(unchecked)),
    )


def render_text(report: SchemaCompatReport) -> str:
    """Render a report as plain text suitable for sharing."""
    lines = [f"Graded schema compatibility: {report.status}"]
    lines += [f"[{item.kind}] {item.message}" for item in report.findings]
    lines += [f"[unchecked] {path} changed; review by hand" for path in report.unchecked]
    lines.append("Scope: required field additions and type narrowing only.")
    lines.append("The Ormas team")
    return "\n".join(lines) + "\n"
