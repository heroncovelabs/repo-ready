"""Resolve layered multi-environment configuration with provenance tracking.

Configuration is described as named :class:`Layer` objects.  Each layer may
``extend`` one parent layer, so a typical setup is ``base`` <- ``production``
plus an optional set of ad-hoc overrides applied last.  :func:`resolve` walks
the inheritance chain from the root down to the requested environment, deep
merges every layer (later layers win, mappings merge recursively, any other
value replaces wholesale) and finally applies the overrides as a layer named
:data:`OVERRIDE_LAYER`.

Every leaf of the merged result is recorded in ``provenance``: an exact dotted
key path (``"db.pool.size"``) mapped to the name of the layer that set it last.
Inheritance cycles raise :class:`InheritanceCycleError` naming the full cycle.

String values may reference variables as ``${NAME}``.  Interpolation is fail
closed: a reference to an unknown variable, or a malformed reference, raises
:class:`UnresolvedVariableError` listing every offending key path instead of
leaving the placeholder in place.

:func:`validate_schema` checks resolved values against :class:`FieldSpec`
entries (``str``, ``int``, ``float``, ``bool``, ``enum``; optional numeric
``minimum``/``maximum`` range; ``required``) and returns sorted violations.

Only the standard library is used.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ConfigResolutionError",
    "FieldSpec",
    "InheritanceCycleError",
    "Layer",
    "OVERRIDE_LAYER",
    "ResolvedConfig",
    "SchemaViolation",
    "UnknownLayerError",
    "UnresolvedVariableError",
    "flatten",
    "interpolate",
    "missing_required",
    "resolve",
    "resolve_chain",
    "validate_schema",
]

OVERRIDE_LAYER = "override"

FIELD_TYPES = frozenset({"str", "int", "float", "bool", "enum"})

_REFERENCE = re.compile(r"\$\{([^${}]*)\}")
_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ConfigResolutionError(ValueError):
    """Base class for every configuration resolution failure."""


class UnknownLayerError(ConfigResolutionError):
    """A requested or extended layer name is not defined."""


class InheritanceCycleError(ConfigResolutionError):
    """The ``extends`` links of the layers form a cycle."""

    def __init__(self, cycle: Sequence[str]) -> None:
        self.cycle = tuple(cycle)
        super().__init__("inheritance cycle: " + " -> ".join(self.cycle))


class UnresolvedVariableError(ConfigResolutionError):
    """One or more ``${VAR}`` references could not be resolved."""

    def __init__(self, unresolved: Sequence[tuple[str, str]]) -> None:
        self.unresolved = tuple(sorted(unresolved))
        details = ", ".join(f"{path}: {ref}" for path, ref in self.unresolved)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class Layer:
    """A named configuration layer that optionally extends a parent layer."""

    name: str
    values: Mapping[str, Any]
    extends: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ConfigResolutionError("layer name must be a non-empty string")
        if not isinstance(self.values, Mapping):
            raise ConfigResolutionError(f"layer {self.name!r} values must be a mapping")
        _check_keys(self.values, self.name, "")


@dataclass(frozen=True)
class ResolvedConfig:
    """The merged result of a layer chain.

    ``raw`` is the merged configuration before interpolation and ``values``
    after it.  ``provenance`` maps each dotted leaf path to the layer that set
    it.  ``layer_keys`` holds, for every applied layer, the dotted leaf paths
    that layer declared, whether or not a later layer replaced them.
    """

    environment: str
    chain: tuple[str, ...]
    values: dict[str, Any]
    raw: dict[str, Any]
    provenance: dict[str, str]
    layer_keys: dict[str, frozenset[str]] = field(default_factory=dict)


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
            raise ValueError(f"unknown field type: {self.type!r}")
        if self.type == "enum" and not self.choices:
            raise ValueError("enum fields need at least one choice")
        if self.type != "enum" and self.choices:
            raise ValueError("choices are only valid for enum fields")
        has_range = self.minimum is not None or self.maximum is not None
        if has_range and self.type not in ("int", "float"):
            raise ValueError("minimum/maximum are only valid for int and float fields")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("minimum must not exceed maximum")


@dataclass(frozen=True, order=True)
class SchemaViolation:
    """One schema check failure; ``code`` is required/type/enum/range."""

    path: str
    code: str
    message: str


def resolve_chain(layers: Mapping[str, Layer], environment: str) -> list[str]:
    """Return the layer names from the root ancestor down to ``environment``.

    Raises :class:`UnknownLayerError` for an undefined layer and
    :class:`InheritanceCycleError` when the ``extends`` links loop.
    """
    chain: list[str] = []
    current: str | None = environment
    while current is not None:
        if current in chain:
            cycle = chain[chain.index(current):] + [current]
            raise InheritanceCycleError(cycle)
        if current not in layers:
            raise UnknownLayerError(f"unknown layer: {current!r}")
        chain.append(current)
        current = layers[current].extends
    chain.reverse()
    return chain


def resolve(
    layers: Sequence[Layer] | Mapping[str, Layer],
    environment: str,
    *,
    overrides: Mapping[str, Any] | None = None,
    variables: Mapping[str, str] | None = None,
) -> ResolvedConfig:
    """Merge the chain ending at ``environment`` plus ``overrides``.

    ``variables`` supplies the values for ``${VAR}`` references; any
    reference it cannot satisfy raises :class:`UnresolvedVariableError`.
    """
    by_name = _index_layers(layers)
    chain = resolve_chain(by_name, environment)
    applied = [by_name[name] for name in chain]
    if overrides:
        applied.append(Layer(OVERRIDE_LAYER, overrides))

    raw: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    layer_keys: dict[str, frozenset[str]] = {}
    for layer in applied:
        _merge(raw, layer.values, layer.name, "", provenance)
        layer_keys[layer.name] = frozenset(flatten(layer.values))

    return ResolvedConfig(
        environment=environment,
        chain=tuple(layer.name for layer in applied),
        values=interpolate(raw, variables or {}),
        raw=raw,
        provenance=dict(sorted(provenance.items())),
        layer_keys=layer_keys,
    )


def interpolate(values: Mapping[str, Any], variables: Mapping[str, str]) -> dict[str, Any]:
    """Return a copy of ``values`` with every ``${VAR}`` reference substituted.

    Raises :class:`UnresolvedVariableError` listing each key path holding an
    unknown variable or a malformed reference.
    """
    unresolved: list[tuple[str, str]] = []
    result = _interpolate_node(values, variables, "", unresolved)
    if unresolved:
        raise UnresolvedVariableError(unresolved)
    return result


def flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Map every leaf of a nested mapping to its dotted key path."""
    leaves: dict[str, Any] = {}
    for key, value in values.items():
        path = _join(prefix, key)
        if isinstance(value, Mapping) and value:
            leaves.update(flatten(value, path))
        else:
            leaves[path] = value
    return leaves


def missing_required(values: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> list[str]:
    """Return the sorted dotted paths the schema requires but ``values`` lacks."""
    leaves = flatten(values)
    return sorted(
        path for path, spec in schema.items() if spec.required and path not in leaves
    )


def validate_schema(
    values: Mapping[str, Any], schema: Mapping[str, FieldSpec]
) -> list[SchemaViolation]:
    """Check ``values`` against ``schema`` and return sorted violations."""
    leaves = flatten(values)
    violations = [
        SchemaViolation(path, "required", "required key is missing")
        for path in missing_required(values, schema)
    ]
    for path, spec in schema.items():
        if path in leaves:
            violations.extend(_check_value(path, leaves[path], spec))
    return sorted(violations)


def _check_value(path: str, value: Any, spec: FieldSpec) -> list[SchemaViolation]:
    if spec.type == "enum":
        if value not in spec.choices:
            allowed = ", ".join(repr(choice) for choice in spec.choices)
            return [SchemaViolation(path, "enum", f"{value!r} is not one of {allowed}")]
        return []
    if not _matches_type(value, spec.type):
        return [
            SchemaViolation(
                path, "type", f"expected {spec.type}, got {type(value).__name__}"
            )
        ]
    if spec.minimum is not None and value < spec.minimum:
        return [SchemaViolation(path, "range", f"{value!r} is below minimum {spec.minimum!r}")]
    if spec.maximum is not None and value > spec.maximum:
        return [SchemaViolation(path, "range", f"{value!r} is above maximum {spec.maximum!r}")]
    return []


def _matches_type(value: Any, type_name: str) -> bool:
    if type_name == "bool":
        return isinstance(value, bool)
    if type_name == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_name == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, str)


def _index_layers(layers: Sequence[Layer] | Mapping[str, Layer]) -> dict[str, Layer]:
    items = layers.values() if isinstance(layers, Mapping) else layers
    by_name: dict[str, Layer] = {}
    for layer in items:
        if layer.name == OVERRIDE_LAYER:
            raise ConfigResolutionError(f"layer name {OVERRIDE_LAYER!r} is reserved")
        if layer.name in by_name:
            raise ConfigResolutionError(f"duplicate layer name: {layer.name!r}")
        by_name[layer.name] = layer
    return by_name


def _merge(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    prefix: str,
    provenance: dict[str, str],
) -> None:
    for key, value in source.items():
        path = _join(prefix, key)
        existing = target.get(key)
        if isinstance(value, Mapping) and value:
            if not isinstance(existing, dict):
                _drop_provenance(provenance, path)
                target[key] = existing = {}
            _merge(existing, value, layer, path, provenance)
        else:
            _drop_provenance(provenance, path)
            target[key] = copy.deepcopy(value)
            provenance[path] = layer


def _drop_provenance(provenance: dict[str, str], path: str) -> None:
    provenance.pop(path, None)
    nested = path + "."
    for stale in [key for key in provenance if key.startswith(nested)]:
        del provenance[stale]


def _interpolate_node(
    node: Any,
    variables: Mapping[str, str],
    path: str,
    unresolved: list[tuple[str, str]],
) -> Any:
    if isinstance(node, Mapping):
        return {
            key: _interpolate_node(value, variables, _join(path, key), unresolved)
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [
            _interpolate_node(item, variables, f"{path}[{index}]", unresolved)
            for index, item in enumerate(node)
        ]
    if not isinstance(node, str):
        return node

    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if _VARIABLE_NAME.fullmatch(name) and name in variables:
            return str(variables[name])
        unresolved.append((path, match.group(0)))
        return match.group(0)

    result = _REFERENCE.sub(substitute, node)
    if "${" in _REFERENCE.sub("", node):
        unresolved.append((path, "malformed reference"))
    return result


def _check_keys(values: Mapping[str, Any], layer: str, prefix: str) -> None:
    for key, value in values.items():
        if not isinstance(key, str) or not key or "." in key:
            raise ConfigResolutionError(
                f"layer {layer!r} has invalid key {key!r} under {prefix or '<root>'!r}"
            )
        if isinstance(value, Mapping):
            _check_keys(value, layer, _join(prefix, key))


def _join(prefix: str, key: str) -> str:
    return f"{prefix}.{key}" if prefix else key
