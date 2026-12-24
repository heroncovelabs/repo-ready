"""Resolve layered multi-environment configuration with provenance.

Pure standard library.  A configuration is a set of named :class:`Layer`
objects, each optionally ``extends``-ing a parent, for example::

    base  <-  production  <-  production-eu

:func:`resolve_chain` follows ``extends`` links from a target layer back to
its root and raises :class:`InheritanceCycleError` when a layer is reached
twice.  :func:`resolve` deep-merges the chain root first (base ->
environment -> override): nested mappings merge key by key, any other value
(scalars, lists, empty mappings) replaces what an earlier layer set.  The
result records, for every leaf, the dotted key path and the name of the layer
that set it.

String values may reference variables as ``${NAME}``.  Interpolation is fail
closed: every unknown, empty or unterminated reference is collected and
raised together as :class:`UnresolvedVariableError`, so a partially
substituted configuration is never returned.

:func:`validate` checks resolved values against a schema of
:class:`FieldSpec` entries keyed by dotted path (types ``str``, ``int``,
``float``, ``bool`` and ``enum``, optional ``minimum``/``maximum`` range and
``required``) and returns sorted :class:`SchemaViolation` records.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "FIELD_TYPES",
    "ConfigError",
    "FieldSpec",
    "InheritanceCycleError",
    "Layer",
    "ResolvedConfig",
    "SchemaViolation",
    "UnknownLayerError",
    "UnresolvedVariableError",
    "flatten",
    "interpolate",
    "resolve",
    "resolve_chain",
    "validate",
]

#: Types a :class:`FieldSpec` may declare.
FIELD_TYPES = frozenset({"str", "int", "float", "bool", "enum"})

_VARIABLE = re.compile(r"\$\{([^}]*)\}|\$\{")
_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ConfigError(ValueError):
    """Base class for configuration resolution errors."""


class UnknownLayerError(ConfigError):
    """A target or ``extends`` reference names a layer that does not exist."""

    def __init__(self, name: str, referenced_by: str | None = None) -> None:
        self.name = name
        self.referenced_by = referenced_by
        where = f" (extended by {referenced_by!r})" if referenced_by else ""
        super().__init__(f"unknown layer {name!r}{where}")


class InheritanceCycleError(ConfigError):
    """The ``extends`` links of the target layer form a cycle."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("inheritance cycle: " + " -> ".join(cycle))


class UnresolvedVariableError(ConfigError):
    """One or more ``${NAME}`` references could not be resolved."""

    def __init__(self, unresolved: tuple[tuple[str, str], ...]) -> None:
        #: Sorted ``(dotted path, reference)`` pairs.
        self.unresolved = unresolved
        details = ", ".join(f"{path}: ${{{name}}}" for path, name in unresolved)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class Layer:
    """A named configuration layer, optionally extending a parent layer."""

    name: str
    values: Mapping[str, Any]
    extends: str | None = None


@dataclass(frozen=True)
class ResolvedConfig:
    """Merged values plus the layer that set each leaf (by dotted path)."""

    values: dict[str, Any]
    provenance: dict[str, str]
    chain: tuple[str, ...]


@dataclass(frozen=True)
class FieldSpec:
    """Schema entry for one dotted key path."""

    type: str
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in FIELD_TYPES:
            raise ValueError(f"unsupported field type {self.type!r}")
        if self.type == "enum" and not self.choices:
            raise ValueError("enum fields need at least one choice")


@dataclass(frozen=True, order=True)
class SchemaViolation:
    """A resolved value that does not satisfy its :class:`FieldSpec`."""

    path: str
    message: str


def resolve_chain(layers: Mapping[str, Layer], target: str) -> tuple[str, ...]:
    """Return layer names from root to *target* following ``extends`` links."""
    if target not in layers:
        raise UnknownLayerError(target)
    chain: list[str] = []
    name: str | None = target
    referenced_by: str | None = None
    while name is not None:
        if name in chain:
            cycle = chain[chain.index(name) :] + [name]
            raise InheritanceCycleError(tuple(cycle))
        if name not in layers:
            raise UnknownLayerError(name, referenced_by)
        chain.append(name)
        referenced_by, name = name, layers[name].extends
    return tuple(reversed(chain))


def resolve(
    layers: Mapping[str, Layer],
    target: str,
    variables: Mapping[str, Any] | None = None,
) -> ResolvedConfig:
    """Deep-merge the chain ending at *target*.

    When *variables* is given, ``${NAME}`` references are interpolated
    afterwards (see :func:`interpolate`); otherwise values are left raw.
    """
    chain = resolve_chain(layers, target)
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for name in chain:
        _merge(values, layers[name].values, name, "", provenance)
    if variables is not None:
        values = interpolate(values, variables)
    return ResolvedConfig(values, dict(sorted(provenance.items())), chain)


def flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Map every leaf of *values* to its dotted key path."""
    flat: dict[str, Any] = {}
    for key, value in values.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping) and value:
            flat.update(flatten(value, path))
        else:
            flat[path] = value
    return flat


def interpolate(values: Mapping[str, Any], variables: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of *values* with ``${NAME}`` references substituted.

    A string that is exactly one reference takes the variable's value as is;
    references embedded in longer strings are substituted with ``str()``.
    Raises :class:`UnresolvedVariableError` listing every bad reference.
    """
    unresolved: list[tuple[str, str]] = []
    result = _interpolate(values, variables, "", unresolved)
    if unresolved:
        raise UnresolvedVariableError(tuple(sorted(set(unresolved))))
    return result


def validate(values: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> list[SchemaViolation]:
    """Check resolved *values* against *schema*; return sorted violations."""
    flat = flatten(values)
    violations: list[SchemaViolation] = []
    for path, spec in schema.items():
        if path not in flat:
            if spec.required:
                violations.append(SchemaViolation(path, "required key is missing"))
            continue
        message = _check(flat[path], spec)
        if message:
            violations.append(SchemaViolation(path, message))
    return sorted(violations)


def _merge(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    prefix: str,
    provenance: dict[str, str],
) -> None:
    for key, value in source.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        provenance.pop(path, None)
        if isinstance(value, Mapping) and value:
            existing = target.get(key)
            if not isinstance(existing, dict):
                _drop_subtree(provenance, path)
                existing = target[key] = {}
            _merge(existing, value, layer, path, provenance)
        else:
            _drop_subtree(provenance, path)
            target[key] = copy.deepcopy(value)
            provenance[path] = layer


def _drop_subtree(provenance: dict[str, str], path: str) -> None:
    for stale in [p for p in provenance if p.startswith(path + ".")]:
        del provenance[stale]


def _interpolate(value: Any, variables: Mapping[str, Any], path: str, unresolved: list[tuple[str, str]]) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _interpolate(item, variables, f"{path}.{key}" if path else str(key), unresolved)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_interpolate(item, variables, f"{path}[{i}]", unresolved) for i, item in enumerate(value)]
    if not isinstance(value, str) or "${" not in value:
        return value

    def known(name: str | None) -> bool:
        return name is not None and bool(_VARIABLE_NAME.fullmatch(name)) and name in variables

    def lookup(match: re.Match[str]) -> str:
        name = match.group(1)
        if not known(name):
            unresolved.append((path, match.group(0) if name is None else name))
            return match.group(0)
        return str(variables[name])

    whole = _VARIABLE.fullmatch(value)
    if whole and known(whole.group(1)):
        return copy.deepcopy(variables[whole.group(1)])
    return _VARIABLE.sub(lookup, value)


def _check(value: Any, spec: FieldSpec) -> str | None:
    if spec.type == "enum":
        if value not in spec.choices:
            return f"value {value!r} is not one of {list(spec.choices)!r}"
        return None
    if spec.type == "bool":
        return None if isinstance(value, bool) else f"expected bool, got {type(value).__name__}"
    if spec.type == "str":
        return None if isinstance(value, str) else f"expected str, got {type(value).__name__}"
    numeric = (int,) if spec.type == "int" else (int, float)
    if isinstance(value, bool) or not isinstance(value, numeric):
        return f"expected {spec.type}, got {type(value).__name__}"
    if spec.minimum is not None and value < spec.minimum:
        return f"value {value!r} is below minimum {spec.minimum!r}"
    if spec.maximum is not None and value > spec.maximum:
        return f"value {value!r} is above maximum {spec.maximum!r}"
    return None
