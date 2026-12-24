"""Resolve layered multi-environment configuration with provenance.

A configuration is described as named :class:`Layer` objects.  Each layer may
``extend`` one parent, forming a chain such as ``base -> staging ->
staging-override``.  :func:`resolve` walks the chain from the requested target
up to its root, rejects unknown parents and inheritance cycles, and deep-merges
the layers root first:

- nested mappings merge key by key;
- any other value (scalars, lists, ``None``) replaces what was there before,
  including a whole subtree.

Every leaf of the merged result is tracked in
:attr:`ResolvedConfig.provenance`, which maps its exact dotted key path (for
example ``"db.pool.size"``) to the name of the layer that last set it.  Because
paths are dotted, mapping keys must be non-empty strings without ``"."``.

:func:`interpolate` substitutes ``${VAR}`` references from a variables mapping
and fails closed: every unresolved or malformed reference is collected and
reported in a single :class:`UnresolvedVariableError`.  A string consisting of
exactly one reference takes the variable's value unchanged (keeping its type);
references embedded in longer strings are rendered with ``str``.

:func:`validate_schema` checks leaves against :class:`FieldSpec` entries that
declare a type (``str``, ``int``, ``float``, ``bool`` or ``enum``), an
optional inclusive numeric range and whether the key is required.

Only the standard library is used.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "FIELD_TYPES",
    "ConfigResolutionError",
    "FieldSpec",
    "InheritanceCycleError",
    "Layer",
    "ResolvedConfig",
    "SchemaViolation",
    "UnknownLayerError",
    "UnresolvedVariableError",
    "flatten",
    "inheritance_chain",
    "interpolate",
    "resolve",
    "validate_schema",
]

FIELD_TYPES = ("str", "int", "float", "bool", "enum")

_REFERENCE = re.compile(r"\$\{([^{}]*)\}")
_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ConfigResolutionError(Exception):
    """Base class for configuration resolution failures."""


class UnknownLayerError(ConfigResolutionError):
    """A target or ``extends`` reference names a layer that does not exist."""

    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"unknown configuration layer: {name!r}")


class InheritanceCycleError(ConfigResolutionError):
    """The ``extends`` references form a cycle.

    ``cycle`` lists the layers in visiting order and repeats the first one at
    the end, e.g. ``("a", "b", "a")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("inheritance cycle: " + " -> ".join(cycle))


class UnresolvedVariableError(ConfigResolutionError):
    """One or more ``${VAR}`` references could not be resolved.

    ``unresolved`` holds sorted ``(dotted path, variable name)`` pairs.
    """

    def __init__(self, unresolved: tuple[tuple[str, str], ...]) -> None:
        self.unresolved = unresolved
        details = ", ".join(f"{path}: ${{{name}}}" for path, name in unresolved)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class Layer:
    """One named configuration layer, optionally extending a parent layer."""

    name: str
    values: Mapping[str, Any] = field(default_factory=dict)
    extends: str | None = None


@dataclass(frozen=True)
class ResolvedConfig:
    """The merged configuration for ``target``.

    ``chain`` lists the layers root first.  ``provenance`` maps every dotted
    leaf path of ``values`` to the layer that set it, and ``layer_keys`` maps
    each layer in the chain to the sorted leaf paths it declares itself.
    """

    target: str
    chain: tuple[str, ...]
    values: dict[str, Any]
    provenance: dict[str, str]
    layer_keys: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class FieldSpec:
    """Schema entry for one dotted leaf path.

    ``choices`` lists the allowed values of an ``enum``; ``minimum`` and
    ``maximum`` bound ``int`` and ``float`` values inclusively.
    """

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
        has_range = self.minimum is not None or self.maximum is not None
        if has_range and self.type not in ("int", "float"):
            raise ValueError("ranges only apply to int and float fields")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("minimum must not exceed maximum")


@dataclass(frozen=True)
class SchemaViolation:
    """A schema check that failed; ``code`` is required, type, enum or range."""

    path: str
    code: str
    message: str


def inheritance_chain(layers: Iterable[Layer], target: str) -> tuple[str, ...]:
    """Return the layer names from the root down to ``target``.

    Raises :class:`UnknownLayerError` for a missing layer,
    :class:`InheritanceCycleError` for a cycle and :class:`ValueError` when two
    layers share a name.
    """
    index = _index_layers(layers)
    visited: list[str] = []
    positions: dict[str, int] = {}
    name: str | None = target
    while name is not None:
        if name in positions:
            raise InheritanceCycleError(tuple(visited[positions[name]:]) + (name,))
        if name not in index:
            raise UnknownLayerError(name)
        positions[name] = len(visited)
        visited.append(name)
        name = index[name].extends
    return tuple(reversed(visited))


def resolve(layers: Iterable[Layer], target: str) -> ResolvedConfig:
    """Deep-merge the inheritance chain of ``target`` and track provenance."""
    index = _index_layers(layers)
    chain = inheritance_chain(index.values(), target)
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    layer_keys: dict[str, tuple[str, ...]] = {}
    for name in chain:
        layer_values = index[name].values
        _merge(values, layer_values, name, "", provenance)
        layer_keys[name] = tuple(sorted(flatten(layer_values)))
    return ResolvedConfig(
        target=target,
        chain=chain,
        values=values,
        provenance=dict(sorted(provenance.items())),
        layer_keys=layer_keys,
    )


def flatten(values: Mapping[str, Any]) -> dict[str, Any]:
    """Return the leaves of a nested mapping keyed by dotted path.

    Empty mappings have no leaves and therefore do not appear.
    """
    return dict(_leaves(values, ""))


def interpolate(values: Mapping[str, Any], variables: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``values`` with ``${VAR}`` references substituted.

    Strings inside nested mappings and lists are processed; list items are
    reported with ``[index]`` suffixes.  Raises
    :class:`UnresolvedVariableError` listing every reference that names a
    missing variable or is not a valid variable name.
    """
    unresolved: list[tuple[str, str]] = []
    result = _interpolate(values, variables, "", unresolved)
    if unresolved:
        raise UnresolvedVariableError(tuple(sorted(set(unresolved))))
    return result


def validate_schema(
    values: Mapping[str, Any], schema: Mapping[str, FieldSpec]
) -> list[SchemaViolation]:
    """Check the leaves of ``values`` against ``schema``, sorted by path."""
    leaves = flatten(values)
    violations: list[SchemaViolation] = []
    for path in sorted(schema):
        spec = schema[path]
        if path not in leaves:
            if spec.required:
                violations.append(
                    SchemaViolation(path, "required", "required key is missing")
                )
            continue
        violation = _check_value(path, leaves[path], spec)
        if violation is not None:
            violations.append(violation)
    return violations


def _index_layers(layers: Iterable[Layer]) -> dict[str, Layer]:
    index: dict[str, Layer] = {}
    for layer in layers:
        if layer.name in index:
            raise ValueError(f"duplicate configuration layer: {layer.name!r}")
        index[layer.name] = layer
    return index


def _join(prefix: str, key: object) -> str:
    if not isinstance(key, str) or not key or "." in key:
        location = prefix or "<root>"
        raise ConfigResolutionError(
            f"invalid key {key!r} under {location}: keys must be non-empty "
            "strings without '.'"
        )
    return f"{prefix}.{key}" if prefix else key


def _merge(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    prefix: str,
    provenance: dict[str, str],
) -> None:
    for key, value in source.items():
        path = _join(prefix, key)
        if isinstance(value, Mapping):
            if not isinstance(target.get(key), dict):
                _forget(provenance, path)
                target[key] = {}
            _merge(target[key], value, layer, path, provenance)
        else:
            _forget(provenance, path)
            target[key] = copy.deepcopy(value)
            provenance[path] = layer


def _forget(provenance: dict[str, str], path: str) -> None:
    for known in [p for p in provenance if p == path or p.startswith(path + ".")]:
        del provenance[known]


def _leaves(values: Mapping[str, Any], prefix: str) -> Iterator[tuple[str, Any]]:
    for key, value in values.items():
        path = _join(prefix, key)
        if isinstance(value, Mapping):
            yield from _leaves(value, path)
        else:
            yield path, value


def _interpolate(
    value: Any,
    variables: Mapping[str, Any],
    path: str,
    unresolved: list[tuple[str, str]],
) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _interpolate(item, variables, _join(path, key), unresolved)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _interpolate(item, variables, f"{path}[{position}]", unresolved)
            for position, item in enumerate(value)
        ]
    if not isinstance(value, str):
        return value
    missing = [
        name
        for name in _REFERENCE.findall(value)
        if not _VARIABLE_NAME.fullmatch(name) or name not in variables
    ]
    if missing:
        unresolved.extend((path, name) for name in missing)
        return value
    whole = _REFERENCE.fullmatch(value)
    if whole:
        return variables[whole.group(1)]
    return _REFERENCE.sub(lambda match: str(variables[match.group(1)]), value)


def _matches_type(value: Any, field_type: str) -> bool:
    if field_type == "str":
        return isinstance(value, str)
    if field_type == "bool":
        return isinstance(value, bool)
    if field_type == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_value(path: str, value: Any, spec: FieldSpec) -> SchemaViolation | None:
    if spec.type == "enum":
        if not any(type(value) is type(c) and value == c for c in spec.choices):
            return SchemaViolation(
                path, "enum", f"{value!r} is not one of {list(spec.choices)!r}"
            )
        return None
    if not _matches_type(value, spec.type):
        return SchemaViolation(
            path, "type", f"expected {spec.type}, got {type(value).__name__}"
        )
    if spec.minimum is not None and value < spec.minimum:
        return SchemaViolation(path, "range", f"{value!r} is below minimum {spec.minimum!r}")
    if spec.maximum is not None and value > spec.maximum:
        return SchemaViolation(path, "range", f"{value!r} is above maximum {spec.maximum!r}")
    return None
