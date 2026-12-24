"""Resolve layered configuration with inheritance, interpolation and a schema.

Configuration is described as named :class:`Layer` objects.  Each layer may
``extend`` one parent, so a typical chain is ``base -> environment ->
override``.  :func:`resolve_chain` walks the ``extends`` links from a target
layer up to its root and fails with :class:`InheritanceCycleError` when a
layer is reached twice.

:func:`merge_layers` deep-merges the chain from root to target: mappings are
merged key by key, every other value (scalars and lists) replaces what an
ancestor set.  Alongside the merged values it records provenance: for every
leaf, keyed by its dotted path (``"db.host"``), the name of the layer that
set it last.

:func:`resolve_config` additionally expands ``${VAR}`` references in string
values and, when a schema is supplied, validates the result.  Both steps fail
closed: an unknown, empty or unterminated reference raises
:class:`UnresolvedVariableError`, and any schema violation raises
:class:`SchemaValidationError`.  A string made of exactly one reference takes
the variable's value unchanged (so ``"${PORT}"`` can become an ``int``);
references embedded in longer text are substituted with ``str(value)``.

Schemas map dotted paths to :class:`FieldSpec` entries supporting the types
``str``, ``int``, ``float`` and ``bool``, ``enum`` choices, inclusive numeric
ranges and required keys.  :func:`validate_schema` returns the violations
sorted by path and code.

Only the standard library is used.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "FIELD_TYPES",
    "ConfigError",
    "FieldSpec",
    "InheritanceCycleError",
    "Layer",
    "ResolvedConfig",
    "SchemaValidationError",
    "SchemaViolation",
    "UnknownLayerError",
    "UnresolvedVariableError",
    "flatten_leaves",
    "interpolate",
    "lookup",
    "merge_layers",
    "resolve_chain",
    "resolve_config",
    "validate_schema",
]

FIELD_TYPES = ("str", "int", "float", "bool", "enum")

_REFERENCE = re.compile(r"\$\{(?P<name>[^}]*)(?P<close>\})?")
_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_MISSING = object()


class ConfigError(ValueError):
    """Base class for configuration resolution errors."""


class UnknownLayerError(ConfigError):
    """A target or ``extends`` reference names a layer that does not exist."""


class InheritanceCycleError(ConfigError):
    """The ``extends`` links of a layer chain loop back on themselves."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("inheritance cycle: " + " -> ".join(cycle))


class UnresolvedVariableError(ConfigError):
    """One or more ``${VAR}`` references could not be resolved.

    ``unresolved`` holds sorted ``(dotted_path, reference)`` pairs.
    """

    def __init__(self, unresolved: Iterable[tuple[str, str]]) -> None:
        self.unresolved = tuple(sorted(set(unresolved)))
        details = ", ".join(f"{path}: {ref}" for path, ref in self.unresolved)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class SchemaViolation:
    """One schema check that failed for the value at ``path``."""

    path: str
    code: str
    message: str


class SchemaValidationError(ConfigError):
    """The resolved configuration does not satisfy its schema."""

    def __init__(self, violations: tuple[SchemaViolation, ...]) -> None:
        self.violations = violations
        details = "; ".join(f"{v.path}: {v.message}" for v in violations)
        super().__init__(f"schema validation failed: {details}")


@dataclass(frozen=True)
class Layer:
    """A named configuration layer, optionally extending a parent layer."""

    name: str
    data: Mapping[str, Any]
    extends: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ConfigError("layer name must be a non-empty string")
        if not isinstance(self.data, Mapping):
            raise ConfigError(f"layer {self.name!r} data must be a mapping")


@dataclass(frozen=True)
class FieldSpec:
    """Schema entry for one dotted key path.

    ``minimum`` and ``maximum`` are inclusive bounds for ``int`` and
    ``float`` fields; ``choices`` lists the allowed values of ``enum`` fields.
    """

    type: str
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in FIELD_TYPES:
            raise ConfigError(f"unknown field type: {self.type!r}")
        if self.type == "enum" and not self.choices:
            raise ConfigError("enum fields need at least one choice")
        if self.type != "enum" and self.choices:
            raise ConfigError("choices are only valid for enum fields")
        has_range = self.minimum is not None or self.maximum is not None
        if has_range and self.type not in ("int", "float"):
            raise ConfigError("ranges are only valid for int and float fields")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ConfigError("minimum must not exceed maximum")


@dataclass(frozen=True)
class ResolvedConfig:
    """Merged configuration for a layer chain.

    ``chain`` lists layer names from root to target and ``provenance`` maps
    every leaf's dotted path to the layer that set it, sorted by path.
    """

    chain: tuple[str, ...]
    values: dict[str, Any]
    provenance: dict[str, str] = field(default_factory=dict)


def _index_layers(layers: Iterable[Layer]) -> dict[str, Layer]:
    index: dict[str, Layer] = {}
    for layer in layers:
        if layer.name in index:
            raise ConfigError(f"duplicate layer name: {layer.name!r}")
        index[layer.name] = layer
    return index


def resolve_chain(layers: Iterable[Layer], target: str) -> tuple[str, ...]:
    """Return layer names from the root ancestor down to ``target``."""
    index = _index_layers(layers)
    visited: list[str] = []
    name: str | None = target
    while name is not None:
        if name in visited:
            raise InheritanceCycleError(tuple(visited[visited.index(name):]) + (name,))
        layer = index.get(name)
        if layer is None:
            raise UnknownLayerError(f"unknown layer: {name!r}")
        visited.append(name)
        name = layer.extends
    return tuple(reversed(visited))


def _check_key(key: object, prefix: str) -> str:
    if not isinstance(key, str) or not key or "." in key:
        raise ConfigError(
            f"invalid key {key!r} under {prefix.rstrip('.') or '<root>'}: "
            "keys must be non-empty strings without dots"
        )
    return key


def _drop_provenance(provenance: dict[str, str], path: str) -> None:
    nested = path + "."
    for recorded in [p for p in provenance if p == path or p.startswith(nested)]:
        del provenance[recorded]


def _merge_into(
    dest: dict[str, Any],
    src: Mapping[str, Any],
    layer: str,
    prefix: str,
    provenance: dict[str, str],
) -> None:
    for key, value in src.items():
        path = prefix + _check_key(key, prefix)
        if isinstance(value, Mapping):
            existing = dest.get(key)
            if not isinstance(existing, dict):
                _drop_provenance(provenance, path)
                existing = dest[key] = {}
            _merge_into(existing, value, layer, path + ".", provenance)
        else:
            _drop_provenance(provenance, path)
            dest[key] = copy.deepcopy(value)
            provenance[path] = layer


def merge_layers(layers: Iterable[Layer], target: str) -> ResolvedConfig:
    """Deep-merge the chain ending at ``target`` and record leaf provenance."""
    index = _index_layers(layers)
    chain = resolve_chain(index.values(), target)
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for name in chain:
        _merge_into(values, index[name].data, name, "", provenance)
    return ResolvedConfig(chain, values, dict(sorted(provenance.items())))


def flatten_leaves(data: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Return ``{dotted_path: value}`` for every non-mapping leaf of ``data``."""
    leaves: dict[str, Any] = {}
    for key, value in data.items():
        path = prefix + _check_key(key, prefix)
        if isinstance(value, Mapping):
            leaves.update(flatten_leaves(value, path + "."))
        else:
            leaves[path] = value
    return leaves


def lookup(data: Mapping[str, Any], path: str, default: Any = None) -> Any:
    """Return the value at dotted ``path`` in ``data``, or ``default``."""
    current: Any = data
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return default
        current = current[part]
    return current


def _interpolate_string(
    text: str,
    path: str,
    variables: Mapping[str, Any],
    unresolved: list[tuple[str, str]],
) -> Any:
    def reference_value(match: re.Match[str]) -> Any:
        name = match.group("name")
        if match.group("close") is None or not _VARIABLE_NAME.match(name):
            unresolved.append((path, match.group(0)))
            return _MISSING
        value = variables.get(name, _MISSING)
        if value is _MISSING:
            unresolved.append((path, match.group(0)))
        return value

    whole = _REFERENCE.fullmatch(text)
    if whole is not None:
        value = reference_value(whole)
        return text if value is _MISSING else value

    def substitute(match: re.Match[str]) -> str:
        value = reference_value(match)
        return match.group(0) if value is _MISSING else str(value)

    return _REFERENCE.sub(substitute, text)


def _interpolate_value(
    value: Any,
    path: str,
    variables: Mapping[str, Any],
    unresolved: list[tuple[str, str]],
) -> Any:
    if isinstance(value, str):
        return _interpolate_string(value, path, variables, unresolved)
    if isinstance(value, Mapping):
        return {
            key: _interpolate_value(item, f"{path}.{key}", variables, unresolved)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _interpolate_value(item, f"{path}[{i}]", variables, unresolved)
            for i, item in enumerate(value)
        ]
    return value


def interpolate(
    values: Mapping[str, Any], variables: Mapping[str, Any]
) -> dict[str, Any]:
    """Return a copy of ``values`` with every ``${VAR}`` reference expanded.

    Raises :class:`UnresolvedVariableError` listing every reference that is
    unknown, empty, malformed or unterminated.
    """
    unresolved: list[tuple[str, str]] = []
    result = {
        key: _interpolate_value(value, key, variables, unresolved)
        for key, value in values.items()
    }
    if unresolved:
        raise UnresolvedVariableError(unresolved)
    return result


def _check_field(path: str, value: Any, spec: FieldSpec) -> list[SchemaViolation]:
    if spec.type == "enum":
        if value not in spec.choices:
            allowed = ", ".join(repr(choice) for choice in spec.choices)
            return [SchemaViolation(path, "enum", f"{value!r} is not one of {allowed}")]
        return []
    if spec.type == "bool":
        valid = isinstance(value, bool)
    elif spec.type == "int":
        valid = isinstance(value, int) and not isinstance(value, bool)
    elif spec.type == "float":
        valid = isinstance(value, (int, float)) and not isinstance(value, bool)
    else:
        valid = isinstance(value, str)
    if not valid:
        return [
            SchemaViolation(
                path, "type", f"expected {spec.type}, got {type(value).__name__}"
            )
        ]
    if spec.minimum is not None and value < spec.minimum:
        return [SchemaViolation(path, "range", f"{value!r} is below {spec.minimum!r}")]
    if spec.maximum is not None and value > spec.maximum:
        return [SchemaViolation(path, "range", f"{value!r} is above {spec.maximum!r}")]
    return []


def validate_schema(
    values: Mapping[str, Any], schema: Mapping[str, FieldSpec]
) -> tuple[SchemaViolation, ...]:
    """Check ``values`` against ``schema`` and return sorted violations."""
    violations: list[SchemaViolation] = []
    for path, spec in schema.items():
        value = lookup(values, path, _MISSING)
        if value is _MISSING:
            if spec.required:
                violations.append(
                    SchemaViolation(path, "required", "required key is missing")
                )
            continue
        violations.extend(_check_field(path, value, spec))
    return tuple(sorted(violations, key=lambda v: (v.path, v.code, v.message)))


def resolve_config(
    layers: Iterable[Layer],
    target: str,
    *,
    variables: Mapping[str, Any] | None = None,
    schema: Mapping[str, FieldSpec] | None = None,
) -> ResolvedConfig:
    """Merge, interpolate and (optionally) validate the chain ending at ``target``."""
    merged = merge_layers(layers, target)
    values = interpolate(merged.values, variables or {})
    if schema:
        violations = validate_schema(values, schema)
        if violations:
            raise SchemaValidationError(violations)
    return ResolvedConfig(merged.chain, values, merged.provenance)
