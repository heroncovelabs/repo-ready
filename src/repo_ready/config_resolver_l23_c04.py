"""Resolve layered configuration with inheritance, interpolation and a schema.

A configuration is described by named :class:`Layer` objects.  Each layer may
``extend`` one parent layer, forming a chain such as ``base -> prod ->
prod-override``.  :func:`resolve` walks the chain from the root to the target
layer and deep-merges the layers in that order:

- nested mappings are merged key by key;
- any other value (scalar or list) replaces whatever the parent set at that
  path, including a whole nested mapping.

Every leaf is addressed by a dotted key path (``"db.pool.size"``) and the
resolver records which layer set each leaf (its *provenance*).  Cycles in the
``extends`` graph and references to unknown layers raise
:class:`InheritanceCycleError` and :class:`UnknownLayerError`.

After merging, ``${VAR}`` references in string values (including strings inside
lists) are replaced from the supplied variables.  Interpolation fails closed: any
reference that cannot be resolved -- an unknown name, an invalid name or an
unterminated ``${`` -- raises :class:`UnresolvedVariableError` listing every
offending path, and no partially interpolated configuration is returned.

:func:`validate` checks resolved values against a schema of :class:`FieldSpec`
entries supporting ``str``, ``int``, ``float``, ``bool`` and ``enum`` types,
numeric ranges and required keys.

Only the standard library is used.
"""

from __future__ import annotations

import copy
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
    "inheritance_chain",
    "resolve",
    "validate",
]

FIELD_TYPES = ("str", "int", "float", "bool", "enum")

_REFERENCE = re.compile(r"\$\{([^}]*)\}")
_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ABSENT = object()


class ConfigError(ValueError):
    """Base class for configuration resolution errors."""


class UnknownLayerError(ConfigError):
    """A layer name (target or ``extends`` parent) is not defined."""


class InheritanceCycleError(ConfigError):
    """The ``extends`` graph contains a cycle; ``cycle`` lists it in order."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("inheritance cycle: " + " -> ".join(cycle))


class UnresolvedVariableError(ConfigError):
    """Some ``${VAR}`` references could not be resolved.

    ``unresolved`` holds sorted ``(dotted_path, reference)`` pairs.
    """

    def __init__(self, unresolved: tuple[tuple[str, str], ...]) -> None:
        self.unresolved = unresolved
        details = ", ".join(f"{path}: {ref}" for path, ref in unresolved)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class Layer:
    """One named configuration layer, optionally extending a parent layer."""

    name: str
    values: Mapping[str, Any]
    extends: str | None = None


@dataclass(frozen=True)
class ResolvedConfig:
    """The result of resolving a layer chain.

    ``chain`` lists layer names from the root to the target.  ``raw_values``
    holds the merged tree before interpolation and ``values`` after it.
    ``provenance`` maps each dotted leaf path to the layer that set it, and
    ``layer_paths`` maps each layer in the chain to the leaf paths it declares.
    """

    target: str
    chain: tuple[str, ...]
    values: dict[str, Any]
    raw_values: dict[str, Any]
    provenance: dict[str, str]
    layer_paths: dict[str, frozenset[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class FieldSpec:
    """Schema entry for one dotted leaf path.

    ``type`` is one of :data:`FIELD_TYPES`.  ``choices`` is required for
    ``enum``; ``minimum``/``maximum`` (inclusive) apply to ``int`` and
    ``float`` only.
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
        if self.type != "enum" and self.choices:
            raise ValueError("choices are only valid for enum fields")
        has_range = self.minimum is not None or self.maximum is not None
        if has_range and self.type not in ("int", "float"):
            raise ValueError("ranges are only valid for int and float fields")


@dataclass(frozen=True)
class SchemaViolation:
    """A schema check failure; ``code`` is required, type, enum or range."""

    path: str
    code: str
    message: str


def inheritance_chain(layers: Mapping[str, Layer], target: str) -> tuple[str, ...]:
    """Return the layer names from the root ancestor down to ``target``."""
    chain: list[str] = []
    name: str | None = target
    while name is not None:
        if name in chain:
            raise InheritanceCycleError(tuple(chain[chain.index(name) :]) + (name,))
        if name not in layers:
            raise UnknownLayerError(f"unknown layer: {name!r}")
        chain.append(name)
        name = layers[name].extends
    return tuple(reversed(chain))


def resolve(
    layers: Mapping[str, Layer],
    target: str,
    variables: Mapping[str, str] | None = None,
) -> ResolvedConfig:
    """Merge the chain ending at ``target`` and interpolate ``${VAR}`` values."""
    chain = inheritance_chain(layers, target)
    merged: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    layer_paths: dict[str, frozenset[str]] = {}
    for name in chain:
        values = layers[name].values
        _merge(merged, values, name, provenance, "")
        layer_paths[name] = frozenset(flatten(values))
    unresolved: list[tuple[str, str]] = []
    values = _interpolate(merged, dict(variables or {}), "", unresolved)
    if unresolved:
        raise UnresolvedVariableError(tuple(sorted(unresolved)))
    return ResolvedConfig(
        target=target,
        chain=chain,
        values=values,
        raw_values=merged,
        provenance=dict(sorted(provenance.items())),
        layer_paths=layer_paths,
    )


def flatten(values: Mapping[str, Any]) -> dict[str, Any]:
    """Map every dotted leaf path of ``values`` to its value, sorted by path."""
    return dict(sorted(_leaves(values, "")))


def validate(values: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> list[SchemaViolation]:
    """Check ``values`` against ``schema``; return violations sorted by path."""
    violations: list[SchemaViolation] = []
    for path in sorted(schema):
        spec = schema[path]
        value = _lookup(values, path)
        if value is _ABSENT:
            if spec.required:
                violations.append(SchemaViolation(path, "required", "required key is missing"))
            continue
        violation = _check_field(path, spec, value)
        if violation is not None:
            violations.append(violation)
    return violations


def _merge(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    provenance: dict[str, str],
    prefix: str,
) -> None:
    for key, value in source.items():
        if not isinstance(key, str) or not key or "." in key:
            raise ConfigError(f"invalid key {key!r} under {prefix or '<root>'!r} in layer {layer!r}")
        path = prefix + key
        if isinstance(value, Mapping):
            existing = target.get(key)
            if not isinstance(existing, dict):
                _drop_provenance(provenance, path)
                existing = target[key] = {}
            _merge(existing, value, layer, provenance, path + ".")
        else:
            _drop_provenance(provenance, path)
            target[key] = copy.deepcopy(value)
            provenance[path] = layer


def _drop_provenance(provenance: dict[str, str], path: str) -> None:
    nested = path + "."
    for key in [key for key in provenance if key == path or key.startswith(nested)]:
        del provenance[key]


def _leaves(values: Mapping[str, Any], prefix: str) -> Iterator[tuple[str, Any]]:
    for key, value in values.items():
        path = prefix + str(key)
        if isinstance(value, Mapping):
            yield from _leaves(value, path + ".")
        else:
            yield path, value


def _interpolate(value: Any, variables: Mapping[str, str], path: str, unresolved: list[tuple[str, str]]) -> Any:
    if isinstance(value, Mapping):
        prefix = path + "." if path else ""
        return {key: _interpolate(item, variables, prefix + key, unresolved) for key, item in value.items()}
    if isinstance(value, list):
        return [_interpolate(item, variables, path, unresolved) for item in value]
    if not isinstance(value, str):
        return value

    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if _VARIABLE_NAME.fullmatch(name) and name in variables:
            return str(variables[name])
        unresolved.append((path, match.group(0)))
        return match.group(0)

    result = _REFERENCE.sub(substitute, value)
    if "${" in _REFERENCE.sub("", value):
        unresolved.append((path, "${"))
    return result


def _lookup(values: Mapping[str, Any], path: str) -> Any:
    current: Any = values
    for key in path.split("."):
        if not isinstance(current, Mapping) or key not in current:
            return _ABSENT
        current = current[key]
    return current


def _check_field(path: str, spec: FieldSpec, value: Any) -> SchemaViolation | None:
    if spec.type == "enum":
        if value not in spec.choices:
            allowed = ", ".join(repr(choice) for choice in spec.choices)
            return SchemaViolation(path, "enum", f"{value!r} is not one of {allowed}")
        return None
    if not _has_type(value, spec.type):
        return SchemaViolation(path, "type", f"expected {spec.type}, got {type(value).__name__}")
    if spec.minimum is not None and value < spec.minimum:
        return SchemaViolation(path, "range", f"{value!r} is below minimum {spec.minimum!r}")
    if spec.maximum is not None and value > spec.maximum:
        return SchemaViolation(path, "range", f"{value!r} is above maximum {spec.maximum!r}")
    return None


def _has_type(value: Any, type_name: str) -> bool:
    if type_name == "bool":
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False
    if type_name == "int":
        return isinstance(value, int)
    if type_name == "float":
        return isinstance(value, (int, float))
    return isinstance(value, str)
