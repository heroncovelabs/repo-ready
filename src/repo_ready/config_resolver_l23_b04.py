"""Resolve multi-environment configuration through layered inheritance.

A configuration is a set of named ``Layer`` objects, each optionally
``extends``-ing a parent layer (typically ``base -> environment -> override``).
``resolve_config(layers, target, variables)`` walks the inheritance chain from
``target`` up to its root, rejecting cycles and unknown parents, deep-merges the
layers root first, records which layer set each leaf key (provenance, keyed by
dotted path) and interpolates ``${VAR}`` references from ``variables``.
Interpolation fails closed: any unresolved or malformed reference raises
``UnresolvedVariableError``.

``validate_schema(values, schema)`` checks resolved values against typed
``FieldSpec`` entries (``str``, ``int``, ``float``, ``bool``, ``enum``, with
optional ``required`` and numeric ``minimum``/``maximum`` range bounds).

Only the Python standard library is used and all output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ConfigError",
    "FieldSpec",
    "InheritanceCycleError",
    "Layer",
    "ResolvedConfig",
    "SchemaViolation",
    "UnknownLayerError",
    "UnresolvedVariableError",
    "flatten",
    "resolve_config",
    "validate_schema",
]

_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_FIELD_TYPES = frozenset({"bool", "enum", "float", "int", "str"})


class ConfigError(Exception):
    """Base class for configuration resolution errors."""


class InheritanceCycleError(ConfigError):
    """Raised when layer ``extends`` links form a cycle."""

    def __init__(self, cycle: Sequence[str]) -> None:
        self.cycle = tuple(cycle)
        super().__init__("inheritance cycle: " + " -> ".join(self.cycle))


class UnknownLayerError(ConfigError):
    """Raised when a target or ``extends`` parent names an undefined layer."""


class UnresolvedVariableError(ConfigError):
    """Raised when ``${VAR}`` references cannot be resolved."""

    def __init__(self, missing: Sequence[tuple[str, str]]) -> None:
        self.missing = tuple(sorted(missing))
        details = ", ".join(f"{path}: {name}" for path, name in self.missing)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class Layer:
    name: str
    values: Mapping[str, Any]
    extends: str | None = None


@dataclass(frozen=True)
class ResolvedConfig:
    chain: tuple[Layer, ...]
    raw: dict[str, Any]
    values: dict[str, Any]
    provenance: dict[str, str]

    @property
    def chain_names(self) -> tuple[str, ...]:
        return tuple(layer.name for layer in self.chain)


@dataclass(frozen=True)
class FieldSpec:
    type: str
    required: bool = False
    choices: tuple[Any, ...] = field(default_factory=tuple)
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in _FIELD_TYPES:
            raise ValueError(f"unsupported field type: {self.type!r}")
        if self.type == "enum" and not self.choices:
            raise ValueError("enum fields need at least one choice")
        if (self.minimum is not None or self.maximum is not None) and self.type not in ("float", "int"):
            raise ValueError("range bounds apply only to int and float fields")


@dataclass(frozen=True)
class SchemaViolation:
    path: str
    message: str


def flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Map every leaf of a nested mapping to its dotted path."""
    leaves: dict[str, Any] = {}
    for key, value in values.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping) and value:
            leaves.update(flatten(value, path))
        else:
            leaves[path] = value
    return leaves


def resolve_config(
    layers: Sequence[Layer], target: str, variables: Mapping[str, str] | None = None
) -> ResolvedConfig:
    """Merge the inheritance chain ending at ``target`` and interpolate variables."""
    chain = _build_chain(layers, target)
    raw: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer in chain:
        _check_keys(layer.values, layer.name, "")
        _deep_merge(raw, layer.values, layer.name, "", provenance)
    missing: list[tuple[str, str]] = []
    values = _interpolate(raw, dict(variables or {}), "", missing)
    if missing:
        raise UnresolvedVariableError(missing)
    return ResolvedConfig(chain=chain, raw=raw, values=values, provenance=dict(sorted(provenance.items())))


def validate_schema(values: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> list[SchemaViolation]:
    """Check resolved ``values`` against ``schema`` keyed by dotted path."""
    leaves = flatten(values)
    violations: list[SchemaViolation] = []
    for path in sorted(schema):
        spec = schema[path]
        if path not in leaves:
            if spec.required:
                violations.append(SchemaViolation(path, "required key is missing"))
            continue
        message = _check_field(leaves[path], spec)
        if message:
            violations.append(SchemaViolation(path, message))
    return violations


def _build_chain(layers: Sequence[Layer], target: str) -> tuple[Layer, ...]:
    by_name: dict[str, Layer] = {}
    for layer in layers:
        if layer.name in by_name:
            raise ConfigError(f"duplicate layer name: {layer.name!r}")
        by_name[layer.name] = layer
    lineage: list[str] = []
    current: str | None = target
    while current is not None:
        if current in lineage:
            raise InheritanceCycleError(lineage[lineage.index(current):] + [current])
        if current not in by_name:
            raise UnknownLayerError(f"unknown layer: {current!r}")
        lineage.append(current)
        current = by_name[current].extends
    return tuple(by_name[name] for name in reversed(lineage))


def _check_keys(values: Mapping[str, Any], layer: str, prefix: str) -> None:
    for key, value in values.items():
        if not isinstance(key, str) or not key or "." in key:
            raise ConfigError(f"layer {layer!r}: invalid key {key!r} under {prefix or '<root>'!r}")
        if isinstance(value, Mapping):
            _check_keys(value, layer, f"{prefix}.{key}" if prefix else key)


def _deep_merge(
    target: dict[str, Any], source: Mapping[str, Any], layer: str, prefix: str, provenance: dict[str, str]
) -> None:
    for key, value in source.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping) and value and isinstance(target.get(key), dict):
            _deep_merge(target[key], value, layer, path, provenance)
            continue
        # Replacing a subtree or leaf discards provenance of everything beneath it.
        for stale in [p for p in provenance if p == path or p.startswith(path + ".")]:
            del provenance[stale]
        if isinstance(value, Mapping) and value:
            target[key] = {}
            _deep_merge(target[key], value, layer, path, provenance)
        else:
            target[key] = _copy(value)
            provenance[path] = layer


def _copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy(item) for item in value]
    return value


def _interpolate(value: Any, variables: Mapping[str, str], path: str, missing: list[tuple[str, str]]) -> Any:
    if isinstance(value, Mapping):
        return {k: _interpolate(v, variables, f"{path}.{k}" if path else k, missing) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(item, variables, path, missing) for item in value]
    if not isinstance(value, str):
        return value

    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in variables:
            missing.append((path, name))
            return match.group(0)
        return str(variables[name])

    result = _REFERENCE.sub(substitute, value)
    # Fail closed on malformed references such as "${" or "${1BAD}".
    leftover = _REFERENCE.sub("", value)
    if "${" in leftover:
        missing.append((path, leftover[leftover.index("${"):]))
    return result


def _check_field(value: Any, spec: FieldSpec) -> str | None:
    if spec.type == "enum":
        if value not in spec.choices:
            return f"expected one of {list(spec.choices)!r}, got {value!r}"
        return None
    if spec.type == "bool":
        ok = isinstance(value, bool)
    elif spec.type == "int":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif spec.type == "float":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    else:
        ok = isinstance(value, str)
    if not ok:
        return f"expected {spec.type}, got {type(value).__name__}"
    if spec.minimum is not None and value < spec.minimum:
        return f"value {value!r} is below minimum {spec.minimum!r}"
    if spec.maximum is not None and value > spec.maximum:
        return f"value {value!r} is above maximum {spec.maximum!r}"
    return None
