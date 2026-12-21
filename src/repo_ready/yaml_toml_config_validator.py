"""Validate service JSON/TOML configs against a lightweight schema.

Pure standard library.  :func:`validate_config` checks an already-parsed config
mapping against a schema and returns a :class:`ConfigValidationReport` holding
sorted :class:`ConfigFinding` records.  :func:`validate_config_text` parses
JSON or TOML text first (with :mod:`json` / :mod:`tomllib`) and reports a
syntax error as a ``parse_error`` finding instead of raising.

The schema
----------
``schema`` maps dotted key paths (``"server.port"``) to field specs.  A field
spec is a mapping with optional keys:

- ``type``: one of :data:`TYPES`; when omitted any value type is accepted;
- ``required`` (bool, default ``True``): whether the key must be present;
- ``min`` / ``max``: inclusive numeric bounds, only for ``integer`` and
  ``number`` fields;
- ``enum``: a non-empty list or tuple of allowed values.

A malformed schema raises :class:`TypeError` (wrong type) or
:class:`ValueError` (empty path, unknown type or key, bad bounds, empty enum).

Findings
--------
Each finding has a ``kind`` (one of :data:`KINDS`), the dotted ``path``
concerned (``""`` for a parse error) and a ``message``.  Booleans are never
accepted as numbers, and NaN never satisfies a bound.  Findings are sorted by
path, then kind in :data:`KINDS` order, so reports are deterministic.
"""

from __future__ import annotations

import json
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "FORMATS",
    "KINDS",
    "TYPES",
    "ConfigFinding",
    "ConfigValidationReport",
    "FieldSpec",
    "parse_config_text",
    "parse_schema",
    "validate_config",
    "validate_config_text",
]

#: Supported config text formats.
FORMATS: tuple[str, ...] = ("json", "toml")

#: Supported field types.
TYPES: tuple[str, ...] = ("string", "integer", "number", "boolean", "array", "table")

#: Finding kinds, in report order within one path.
PARSE_ERROR = "parse_error"
MISSING_KEY = "missing_key"
TYPE_MISMATCH = "type_mismatch"
BELOW_MINIMUM = "below_minimum"
ABOVE_MAXIMUM = "above_maximum"
NOT_IN_ENUM = "not_in_enum"
KINDS: tuple[str, ...] = (PARSE_ERROR, MISSING_KEY, TYPE_MISMATCH, BELOW_MINIMUM, ABOVE_MAXIMUM, NOT_IN_ENUM)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

_SPEC_KEYS = frozenset({"type", "required", "min", "max", "enum"})
_NUMERIC_TYPES = frozenset({"integer", "number"})
_MISSING = object()


@dataclass(frozen=True)
class FieldSpec:
    """One normalised schema entry."""

    path: str
    type: str | None = None
    required: bool = True
    minimum: float | None = None
    maximum: float | None = None
    enum: tuple[object, ...] | None = None


@dataclass(frozen=True)
class ConfigFinding:
    """One schema violation; see the module docstring for the fields."""

    kind: str
    path: str
    message: str


@dataclass(frozen=True)
class ConfigValidationReport:
    """Result of :func:`validate_config` and :func:`validate_config_text`."""

    findings: tuple[ConfigFinding, ...]
    checked: int

    @property
    def ok(self) -> bool:
        """Return ``True`` when the config has no findings."""
        return not self.findings


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _bound(path: str, spec: Mapping[str, object], key: str) -> float | None:
    value = spec.get(key)
    if value is None:
        return None
    if not _is_number(value):
        raise TypeError(f"{key} of {path} must be a number, got {type(value).__name__}")
    if math.isnan(value):
        raise ValueError(f"{key} of {path} must not be NaN")
    return value


def _field_spec(path: object, spec: object) -> FieldSpec:
    if not isinstance(path, str):
        raise TypeError(f"schema path must be a string, got {type(path).__name__}")
    if not path or any(not part for part in path.split(".")):
        raise ValueError(f"invalid schema path: {path!r}")
    if not isinstance(spec, Mapping):
        raise TypeError(f"spec of {path} must be a mapping, got {type(spec).__name__}")
    unknown = sorted(str(key) for key in spec if key not in _SPEC_KEYS)
    if unknown:
        raise ValueError(f"unknown spec keys for {path}: {', '.join(unknown)}")
    field_type = spec.get("type")
    if field_type is not None and field_type not in TYPES:
        raise ValueError(f"unknown type for {path}: {field_type!r}")
    required = spec.get("required", True)
    if not isinstance(required, bool):
        raise TypeError(f"required of {path} must be a bool, got {type(required).__name__}")
    minimum = _bound(path, spec, "min")
    maximum = _bound(path, spec, "max")
    if (minimum is not None or maximum is not None) and field_type not in _NUMERIC_TYPES:
        raise ValueError(f"bounds of {path} need an integer or number type")
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(f"min of {path} exceeds its max")
    enum = spec.get("enum")
    if enum is not None:
        if not isinstance(enum, (list, tuple)):
            raise TypeError(f"enum of {path} must be a list or tuple, got {type(enum).__name__}")
        if not enum:
            raise ValueError(f"enum of {path} must not be empty")
        enum = tuple(enum)
    return FieldSpec(path, field_type, required, minimum, maximum, enum)


def parse_schema(schema: object) -> tuple[FieldSpec, ...]:
    """Normalise ``schema`` into field specs sorted by path."""
    if not isinstance(schema, Mapping):
        raise TypeError(f"schema must be a mapping, got {type(schema).__name__}")
    specs = [_field_spec(path, spec) for path, spec in schema.items()]
    return tuple(sorted(specs, key=lambda spec: spec.path))


def parse_config_text(text: str, fmt: str) -> dict[str, object]:
    """Parse JSON or TOML ``text`` into a table.

    Raises :class:`ValueError` for an unknown format, a syntax error or a JSON
    document whose top level is not an object.
    """
    if not isinstance(text, str):
        raise TypeError(f"config text must be a string, got {type(text).__name__}")
    if fmt == "toml":
        try:
            return tomllib.loads(text)
        except tomllib.TOMLDecodeError as error:
            raise ValueError(f"invalid TOML: {error}") from error
    if fmt == "json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON: {error}") from error
        if not isinstance(data, dict):
            raise ValueError("invalid JSON: top level must be an object")
        return data
    raise ValueError(f"unknown config format: {fmt!r}; expected one of {', '.join(FORMATS)}")


def _lookup(config: Mapping[str, object], path: str) -> object:
    node: object = config
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return _MISSING
        node = node[part]
    return node


def _matches_type(value: object, field_type: str) -> bool:
    if field_type == "string":
        return isinstance(value, str)
    if field_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if field_type == "number":
        return _is_number(value)
    if field_type == "boolean":
        return isinstance(value, bool)
    if field_type == "array":
        return isinstance(value, list)
    return isinstance(value, Mapping)


def _in_enum(value: object, enum: tuple[object, ...]) -> bool:
    # Compare type-strictly so that True does not match 1, nor 1 match 1.0.
    return any(type(value) is type(allowed) and value == allowed for allowed in enum)


def _check_field(spec: FieldSpec, value: object) -> list[ConfigFinding]:
    path = spec.path
    if value is _MISSING:
        if spec.required:
            return [ConfigFinding(MISSING_KEY, path, f"required key {path} is missing")]
        return []
    if spec.type is not None and not _matches_type(value, spec.type):
        message = f"{path} must be of type {spec.type}, got {type(value).__name__}"
        return [ConfigFinding(TYPE_MISMATCH, path, message)]
    findings: list[ConfigFinding] = []
    if _is_number(value):
        # ``not >=`` / ``not <=`` so that NaN fails both bounds.
        if spec.minimum is not None and not value >= spec.minimum:
            message = f"{path} is {value!r}, below the minimum {spec.minimum!r}"
            findings.append(ConfigFinding(BELOW_MINIMUM, path, message))
        if spec.maximum is not None and not value <= spec.maximum:
            message = f"{path} is {value!r}, above the maximum {spec.maximum!r}"
            findings.append(ConfigFinding(ABOVE_MAXIMUM, path, message))
    if spec.enum is not None and not _in_enum(value, spec.enum):
        allowed = ", ".join(repr(item) for item in spec.enum)
        findings.append(ConfigFinding(NOT_IN_ENUM, path, f"{path} is {value!r}, expected one of {allowed}"))
    return findings


def validate_config(config: Mapping[str, object], schema: object) -> ConfigValidationReport:
    """Validate a parsed ``config`` against ``schema``; see the module docstring."""
    specs = parse_schema(schema)
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    findings: list[ConfigFinding] = []
    for spec in specs:
        findings.extend(_check_field(spec, _lookup(config, spec.path)))
    findings.sort(key=lambda finding: (finding.path, _KIND_ORDER[finding.kind]))
    return ConfigValidationReport(tuple(findings), len(specs))


def validate_config_text(text: str, fmt: str, schema: object) -> ConfigValidationReport:
    """Parse ``text`` as ``fmt`` and validate it against ``schema``.

    A syntax error yields a report with a single ``parse_error`` finding; an
    unknown format or a malformed schema still raises.
    """
    specs = parse_schema(schema)
    if fmt not in FORMATS:
        raise ValueError(f"unknown config format: {fmt!r}; expected one of {', '.join(FORMATS)}")
    try:
        config = parse_config_text(text, fmt)
    except ValueError as error:
        return ConfigValidationReport((ConfigFinding(PARSE_ERROR, "", str(error)),), len(specs))
    return validate_config(config, schema)
