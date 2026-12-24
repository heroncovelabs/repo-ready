"""Resolve layered multi-environment configuration with provenance.

Pure standard library.  A configuration is a set of named :class:`Layer`
objects, each optionally extending one parent, for example::

    base  <-  production  <-  production-eu   (base -> environment -> override)

:func:`resolve` walks the ``extends`` chain of a target layer up to its root,
raising :class:`InheritanceCycleError` if a layer is reached twice, and then
deep-merges the layers root first: nested mappings merge key by key, any other
value (scalars and lists) replaces what the parent set.  The result records,
for every leaf, the dotted key path and the name of the layer that set it.

:func:`interpolate` substitutes ``${VAR}`` references in string values and
fails closed: any reference without a value raises
:class:`UnresolvedVariableError` naming every offending key path.

:func:`validate` checks a resolved mapping against a schema of dotted key
paths to :class:`SchemaField` (types ``str``, ``int``, ``float``, ``bool`` and
``enum``, with optional ``minimum``/``maximum`` range and ``required``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ConfigError",
    "InheritanceCycleError",
    "Layer",
    "ResolvedConfig",
    "SchemaField",
    "SchemaViolation",
    "UnresolvedVariableError",
    "flatten",
    "interpolate",
    "inheritance_chain",
    "resolve",
    "validate",
]

_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_.]*)\}")
_TYPES = frozenset({"str", "int", "float", "bool", "enum"})


class ConfigError(ValueError):
    """Raised when layers cannot be resolved."""


class InheritanceCycleError(ConfigError):
    """Raised when the ``extends`` chain of a layer loops back on itself."""

    def __init__(self, cycle: list[str]) -> None:
        self.cycle = cycle
        super().__init__("inheritance cycle: " + " -> ".join(cycle))


class UnresolvedVariableError(ConfigError):
    """Raised when ``${VAR}`` references have no value (fail closed)."""

    def __init__(self, unresolved: dict[str, list[str]]) -> None:
        self.unresolved = unresolved
        details = "; ".join(f"{path}: {', '.join(names)}" for path, names in unresolved.items())
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class Layer:
    """A named configuration layer, optionally extending a parent layer."""

    name: str
    values: Mapping[str, Any]
    extends: str | None = None


@dataclass(frozen=True)
class ResolvedConfig:
    """Merged values, the layer chain (root first) and per-leaf provenance."""

    values: dict[str, Any]
    chain: list[str]
    provenance: dict[str, str]


@dataclass(frozen=True)
class SchemaField:
    """Expected type and constraints of one dotted key path."""

    type: str
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in _TYPES:
            raise ValueError(f"unknown schema type {self.type!r}")
        if self.type == "enum" and not self.choices:
            raise ValueError("enum schema field needs choices")


@dataclass(frozen=True, order=True)
class SchemaViolation:
    """One schema problem: ``code`` is missing, type, enum or range."""

    path: str
    code: str
    message: str = field(compare=False)


def inheritance_chain(layers: Mapping[str, Layer], target: str) -> list[str]:
    """Return layer names from the root down to ``target``."""
    chain: list[str] = []
    current: str | None = target
    while current is not None:
        if current in chain:
            cycle = chain[chain.index(current) :] + [current]
            raise InheritanceCycleError(cycle)
        if current not in layers:
            raise ConfigError(f"unknown layer {current!r}")
        chain.append(current)
        current = layers[current].extends
    chain.reverse()
    return chain


def flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Map every leaf of a nested mapping to its dotted key path."""
    leaves: dict[str, Any] = {}
    for key, value in values.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            leaves.update(flatten(value, f"{path}."))
        else:
            leaves[path] = value
    return leaves


def _merge(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    provenance: dict[str, str],
    prefix: str = "",
) -> None:
    for key, value in source.items():
        path = f"{prefix}{key}"
        existing = target.get(key)
        if isinstance(value, Mapping) and isinstance(existing, dict):
            if value:
                provenance.pop(path, None)  # no longer an empty-mapping leaf
            _merge(existing, value, layer, provenance, f"{path}.")
            continue
        # The new value replaces the whole subtree, so drop stale provenance.
        for stale in [p for p in provenance if p == path or p.startswith(f"{path}.")]:
            del provenance[stale]
        if isinstance(value, Mapping):
            target[key] = {}
            _merge(target[key], value, layer, provenance, f"{path}.")
            if not value:
                provenance[path] = layer
        else:
            target[key] = value
            provenance[path] = layer


def resolve(layers: Mapping[str, Layer] | Iterable[Layer], target: str) -> ResolvedConfig:
    """Deep-merge the inheritance chain of ``target`` with leaf provenance."""
    if not isinstance(layers, Mapping):
        layers = {layer.name: layer for layer in layers}
    chain = inheritance_chain(layers, target)
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for name in chain:
        _merge(values, layers[name].values, name, provenance)
    return ResolvedConfig(values=values, chain=chain, provenance=dict(sorted(provenance.items())))


def interpolate(values: Mapping[str, Any], variables: Mapping[str, Any]) -> dict[str, Any]:
    """Substitute ``${VAR}`` in string values; raise if any has no value."""
    unresolved: dict[str, list[str]] = {}

    def substitute(value: Any, path: str) -> Any:
        if isinstance(value, Mapping):
            return {key: substitute(item, f"{path}{key}.") for key, item in value.items()}
        if isinstance(value, list):
            return [substitute(item, f"{path}{index}.") for index, item in enumerate(value)]
        if not isinstance(value, str):
            return value
        missing = sorted({name for name in _VARIABLE.findall(value) if name not in variables})
        if missing:
            unresolved[path.rstrip(".")] = missing
            return value
        return _VARIABLE.sub(lambda match: str(variables[match.group(1)]), value)

    result = substitute(values, "")
    if unresolved:
        raise UnresolvedVariableError(dict(sorted(unresolved.items())))
    return result


def _lookup(values: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    current: Any = values
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return False, None
        current = current[part]
    return True, current


def _check(path: str, spec: SchemaField, value: Any) -> SchemaViolation | None:
    if spec.type == "enum":
        if value not in spec.choices:
            allowed = ", ".join(map(repr, spec.choices))
            return SchemaViolation(path, "enum", f"{value!r} is not one of {allowed}")
        return None
    expected: dict[str, tuple[type, ...]] = {
        "str": (str,),
        "int": (int,),
        "float": (int, float),
        "bool": (bool,),
    }
    if not isinstance(value, expected[spec.type]) or (spec.type != "bool" and isinstance(value, bool)):
        return SchemaViolation(path, "type", f"expected {spec.type}, got {type(value).__name__}")
    if spec.minimum is not None and value < spec.minimum:
        return SchemaViolation(path, "range", f"{value!r} is below minimum {spec.minimum!r}")
    if spec.maximum is not None and value > spec.maximum:
        return SchemaViolation(path, "range", f"{value!r} is above maximum {spec.maximum!r}")
    return None


def validate(values: Mapping[str, Any], schema: Mapping[str, SchemaField]) -> list[SchemaViolation]:
    """Return sorted schema violations of ``values``."""
    violations: list[SchemaViolation] = []
    for path, spec in schema.items():
        found, value = _lookup(values, path)
        if not found:
            if spec.required:
                violations.append(SchemaViolation(path, "missing", "required key is missing"))
            continue
        violation = _check(path, spec, value)
        if violation is not None:
            violations.append(violation)
    return sorted(violations)
