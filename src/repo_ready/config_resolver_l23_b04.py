"""Resolve multi-environment configuration through layered inheritance.

Each ``ConfigLayer`` has a name, a kind (``base``, ``environment`` or
``override``), a nested mapping of values and an optional ``extends`` naming
its parent layer. ``merge_layers(layers, target)`` follows ``extends`` from the
target back to its root, rejects cycles and out-of-order kinds, and deep-merges
the chain root first: mappings merge key by key, every other value (scalars and
lists) replaces what was inherited. The result records, for every leaf dotted
key path, the name of the layer that set it.

``resolve_config`` additionally expands ``${VAR}`` references in string values
from a variables mapping and fails closed: any unresolved reference raises
``InterpolationError``. ``validate_schema`` checks resolved values against typed
``FieldSpec`` entries (str, int, float, bool, enum, numeric range, required).

Only the Python standard library is used and all output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "LAYER_KINDS",
    "ConfigError",
    "ConfigLayer",
    "FieldSpec",
    "InheritanceCycleError",
    "InterpolationError",
    "MergedConfig",
    "SchemaViolation",
    "get_path",
    "interpolate",
    "merge_layers",
    "resolve_chain",
    "resolve_config",
    "validate_schema",
]

LAYER_KINDS = ("base", "environment", "override")
FIELD_TYPES = frozenset({"str", "int", "float", "bool", "enum"})

_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigError(ValueError):
    """Raised for malformed layers or inheritance chains."""


class InheritanceCycleError(ConfigError):
    """Raised when ``extends`` links form a cycle."""

    def __init__(self, cycle: list[str]) -> None:
        self.cycle = cycle
        super().__init__("inheritance cycle: " + " -> ".join(cycle))


class InterpolationError(ConfigError):
    """Raised when ``${VAR}`` references cannot be resolved."""

    def __init__(self, unresolved: list[tuple[str, str]]) -> None:
        self.unresolved = unresolved
        details = ", ".join(f"{path}: ${{{name}}}" for path, name in unresolved)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class ConfigLayer:
    name: str
    kind: str
    data: Mapping[str, Any]
    extends: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in LAYER_KINDS:
            raise ConfigError(f"layer {self.name!r} has unknown kind {self.kind!r}")


@dataclass(frozen=True)
class MergedConfig:
    chain: tuple[str, ...]
    values: dict[str, Any]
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
            raise ConfigError(f"unknown field type {self.type!r}")
        if self.type == "enum" and not self.choices:
            raise ConfigError("enum fields need at least one choice")


@dataclass(frozen=True, order=True)
class SchemaViolation:
    path: str
    message: str


def _index_layers(layers: list[ConfigLayer]) -> dict[str, ConfigLayer]:
    by_name: dict[str, ConfigLayer] = {}
    for layer in layers:
        if layer.name in by_name:
            raise ConfigError(f"duplicate layer {layer.name!r}")
        by_name[layer.name] = layer
    return by_name


def resolve_chain(layers: list[ConfigLayer], target: str) -> list[ConfigLayer]:
    """Return the inheritance chain for ``target``, root layer first."""
    by_name = _index_layers(layers)
    chain: list[ConfigLayer] = []
    seen: list[str] = []
    name: str | None = target
    while name is not None:
        if name in seen:
            raise InheritanceCycleError(seen[seen.index(name) :] + [name])
        if name not in by_name:
            raise ConfigError(f"unknown layer {name!r}")
        seen.append(name)
        chain.append(by_name[name])
        name = by_name[name].extends
    chain.reverse()
    ranks = [LAYER_KINDS.index(layer.kind) for layer in chain]
    if ranks != sorted(ranks):
        order = " -> ".join(f"{layer.name} ({layer.kind})" for layer in chain)
        raise ConfigError(f"layer kinds must follow base -> environment -> override: {order}")
    return chain


def _merge_into(target: dict[str, Any], data: Mapping[str, Any], layer: str, prefix: str, provenance: dict[str, str]) -> None:
    for key, value in data.items():
        if not isinstance(key, str) or not key or "." in key:
            raise ConfigError(f"layer {layer!r} has invalid key {key!r} under {prefix or '<root>'}")
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            if not isinstance(target.get(key), dict):
                provenance.pop(path, None)
                target[key] = {}
            _merge_into(target[key], value, layer, f"{path}.", provenance)
        else:
            if isinstance(target.get(key), dict):
                for stale in [p for p in provenance if p.startswith(f"{path}.")]:
                    del provenance[stale]
            target[key] = value
            provenance[path] = layer


def merge_layers(layers: list[ConfigLayer], target: str) -> MergedConfig:
    """Deep-merge the chain for ``target`` without interpolating variables."""
    chain = resolve_chain(layers, target)
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer in chain:
        _merge_into(values, layer.data, layer.name, "", provenance)
    return MergedConfig(
        chain=tuple(layer.name for layer in chain),
        values=values,
        provenance=dict(sorted(provenance.items())),
    )


def interpolate(values: Mapping[str, Any], variables: Mapping[str, str]) -> dict[str, Any]:
    """Expand ``${VAR}`` in string values; raise if any reference is unresolved."""
    unresolved: list[tuple[str, str]] = []

    def expand(value: Any, path: str) -> Any:
        if isinstance(value, Mapping):
            return {key: expand(item, f"{path}.{key}" if path else key) for key, item in value.items()}
        if isinstance(value, list):
            return [expand(item, f"{path}[{index}]") for index, item in enumerate(value)]
        if isinstance(value, str):
            for name in _VARIABLE.findall(value):
                if name not in variables:
                    unresolved.append((path, name))
            return _VARIABLE.sub(lambda match: str(variables.get(match.group(1), match.group(0))), value)
        return value

    expanded = expand(values, "")
    if unresolved:
        raise InterpolationError(sorted(set(unresolved)))
    return expanded


def resolve_config(layers: list[ConfigLayer], target: str, variables: Mapping[str, str] | None = None) -> MergedConfig:
    """Merge the chain for ``target`` and interpolate variables, failing closed."""
    merged = merge_layers(layers, target)
    return MergedConfig(merged.chain, interpolate(merged.values, variables or {}), merged.provenance)


def get_path(values: Mapping[str, Any], path: str) -> Any:
    """Return the value at dotted ``path``; raise ``KeyError`` if it is absent."""
    current: Any = values
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise KeyError(path)
        current = current[part]
    return current


def _check_field(value: Any, spec: FieldSpec) -> str | None:
    if spec.type == "enum":
        return None if value in spec.choices else f"expected one of {list(spec.choices)!r}, got {value!r}"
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


def validate_schema(values: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> list[SchemaViolation]:
    """Check ``values`` against dotted-path ``schema`` entries; return sorted violations."""
    violations: list[SchemaViolation] = []
    for path, spec in schema.items():
        try:
            value = get_path(values, path)
        except KeyError:
            if spec.required:
                violations.append(SchemaViolation(path, "required key is missing"))
            continue
        message = _check_field(value, spec)
        if message:
            violations.append(SchemaViolation(path, message))
    return sorted(violations)
