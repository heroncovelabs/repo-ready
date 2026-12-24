"""Resolve multi-environment configuration through layer inheritance.

Each ``Layer`` names an optional parent via ``extends``, so a typical setup is
``base`` <- ``production`` <- ``production-hotfix`` (base -> environment ->
override). ``resolve_config(layers, target)`` walks that chain from the root,
deep-merges the layers (mappings merge key by key, any other value replaces
what came before), records which layer set every leaf key (provenance, keyed
by dotted path), and finally expands ``${VAR}`` references from a variables
mapping. Expansion fails closed: an unknown variable raises
``UnresolvedVariableError`` instead of leaving the reference in place.

``validate_config(values, schema)`` checks resolved values against typed
``FieldSpec`` entries (``str``, ``int``, ``float``, ``bool``, ``enum``, numeric
ranges and required keys) and returns violations sorted by dotted path.

Only the Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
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
    "get_path",
    "resolve_chain",
    "resolve_config",
    "validate_config",
]

FIELD_TYPES = frozenset({"bool", "enum", "float", "int", "str"})

_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigError(ValueError):
    """Base class for configuration resolution errors."""


class InheritanceCycleError(ConfigError):
    """Raised when layers extend each other in a loop."""

    def __init__(self, cycle: list[str]) -> None:
        self.cycle = cycle
        super().__init__("inheritance cycle: " + " -> ".join(cycle))


class UnknownLayerError(ConfigError):
    """Raised when a target or ``extends`` names a layer that does not exist."""


class UnresolvedVariableError(ConfigError):
    """Raised when a ``${VAR}`` reference has no value."""

    def __init__(self, variable: str, path: str, layer: str) -> None:
        self.variable = variable
        self.path = path
        self.layer = layer
        super().__init__(f"unresolved variable ${{{variable}}} at {path} (set by layer {layer!r})")


@dataclass(frozen=True)
class Layer:
    name: str
    values: Mapping[str, Any]
    extends: str | None = None


@dataclass(frozen=True)
class ResolvedConfig:
    chain: tuple[str, ...]
    # Merged values before ``${VAR}`` expansion.
    raw: dict[str, Any]
    values: dict[str, Any]
    # Dotted leaf path -> name of the layer that set it.
    provenance: dict[str, str]


@dataclass(frozen=True)
class FieldSpec:
    type: str
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in FIELD_TYPES:
            raise ValueError(f"unknown field type {self.type!r}")
        if self.type == "enum" and not self.choices:
            raise ValueError("enum fields need at least one choice")


@dataclass(frozen=True, order=True)
class SchemaViolation:
    path: str
    message: str
    layer: str | None = field(default=None, compare=False)


def resolve_chain(layers: Mapping[str, Layer], target: str) -> list[str]:
    """Return layer names from the root ancestor down to ``target``."""
    chain: list[str] = []
    name: str | None = target
    while name is not None:
        if name in chain:
            raise InheritanceCycleError([*chain[chain.index(name) :], name])
        if name not in layers:
            referrer = f" (extended by {chain[-1]!r})" if chain else ""
            raise UnknownLayerError(f"unknown layer {name!r}{referrer}")
        chain.append(name)
        name = layers[name].extends
    chain.reverse()
    return chain


def resolve_config(
    layers: Mapping[str, Layer], target: str, variables: Mapping[str, str] | None = None
) -> ResolvedConfig:
    chain = resolve_chain(layers, target)
    raw: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for name in chain:
        _merge(raw, layers[name].values, name, "", provenance)
    values = _interpolate(raw, dict(variables or {}), provenance, "")
    return ResolvedConfig(tuple(chain), raw, values, dict(sorted(provenance.items())))


def flatten(values: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Yield ``(dotted_path, value)`` for every leaf; empty mappings count as leaves."""
    for key in sorted(values):
        path = _join(prefix, key)
        value = values[key]
        if isinstance(value, Mapping) and value:
            yield from flatten(value, path)
        else:
            yield path, value


def get_path(values: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    """Return ``(found, value)`` for a dotted path."""
    current: Any = values
    for key in path.split("."):
        if not isinstance(current, Mapping) or key not in current:
            return False, None
        current = current[key]
    return True, current


def validate_config(
    values: Mapping[str, Any], schema: Mapping[str, FieldSpec], provenance: Mapping[str, str] | None = None
) -> list[SchemaViolation]:
    provenance = provenance or {}
    violations = []
    for path in sorted(schema):
        spec = schema[path]
        found, value = get_path(values, path)
        if not found:
            if spec.required:
                violations.append(SchemaViolation(path, "required key is missing"))
            continue
        message = _check_value(spec, value)
        if message:
            violations.append(SchemaViolation(path, message, provenance.get(path)))
    return violations


def _join(prefix: str, key: Any) -> str:
    if not isinstance(key, str) or not key or "." in key:
        raise ConfigError(f"invalid key {key!r} under {prefix or '<root>'!r}: keys must be non-empty and dot-free")
    return f"{prefix}.{key}" if prefix else key


def _merge(target: dict[str, Any], source: Mapping[str, Any], layer: str, prefix: str, provenance: dict[str, str]) -> None:
    for key, value in source.items():
        path = _join(prefix, key)
        existing = target.get(key)
        if isinstance(value, Mapping) and isinstance(existing, dict):
            _merge(existing, value, layer, path, provenance)
            if not value and not existing:
                provenance[path] = layer
            continue
        _drop_provenance(provenance, path)
        if isinstance(value, Mapping):
            target[key] = {}
            _merge(target[key], value, layer, path, provenance)
            if not value:
                provenance[path] = layer
        else:
            target[key] = value
            provenance[path] = layer


def _drop_provenance(provenance: dict[str, str], path: str) -> None:
    for existing in [p for p in provenance if p == path or p.startswith(path + ".")]:
        del provenance[existing]


def _interpolate(value: Any, variables: Mapping[str, str], provenance: Mapping[str, str], path: str) -> Any:
    if isinstance(value, dict):
        return {key: _interpolate(item, variables, provenance, _join(path, key)) for key, item in value.items()}
    if isinstance(value, list):
        return [_interpolate(item, variables, provenance, path) for item in value]
    if isinstance(value, str):

        def substitute(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in variables:
                raise UnresolvedVariableError(name, path, provenance.get(path, "?"))
            return str(variables[name])

        return _VARIABLE.sub(substitute, value)
    return value


def _check_value(spec: FieldSpec, value: Any) -> str | None:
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
    if spec.type in ("int", "float"):
        if spec.minimum is not None and value < spec.minimum:
            return f"value {value!r} is below minimum {spec.minimum!r}"
        if spec.maximum is not None and value > spec.maximum:
            return f"value {value!r} is above maximum {spec.maximum!r}"
    return None
