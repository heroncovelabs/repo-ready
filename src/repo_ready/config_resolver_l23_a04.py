"""Resolve multi-environment configuration through layered inheritance.

Pure standard library.  A configuration is described by named :class:`Layer`
objects, each holding a nested mapping and optionally naming the layer it
``extends``, for example::

    base        {"db": {"host": "localhost", "port": 5432}}
    production  extends base      {"db": {"host": "${DB_HOST}"}}
    hotfix      extends production {"db": {"port": 6432}}   (kind="override")

:func:`resolve_config` walks the ``extends`` chain from the root down to the
requested layer (base -> environment -> override), deep-merges the mappings
and records, for every leaf key, the dotted path and the name of the layer
that last set it.  A chain that revisits a layer raises
:class:`InheritanceCycleError`.

String values may reference variables as ``${NAME}``.  Interpolation is fail
closed: any placeholder that is unknown, malformed or unterminated raises
:class:`UnresolvedVariableError` listing every offending key path, rather than
leaving the literal text in the resolved configuration.

:func:`validate_schema` checks resolved values against a mapping of dotted
paths to :class:`FieldSpec` (``str``, ``int``, ``float``, ``bool`` or
``enum`` types, an inclusive numeric range and a ``required`` flag).
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "FIELD_TYPES",
    "LAYER_KINDS",
    "ConfigResolutionError",
    "FieldSpec",
    "InheritanceCycleError",
    "Layer",
    "ResolvedConfig",
    "SchemaViolation",
    "UnknownLayerError",
    "UnresolvedVariableError",
    "deep_merge",
    "interpolate",
    "iter_leaves",
    "resolve_chain",
    "resolve_config",
    "validate_schema",
]

#: Types a :class:`FieldSpec` may declare.
FIELD_TYPES: frozenset[str] = frozenset({"str", "int", "float", "bool", "enum"})

#: Roles a :class:`Layer` may play in the inheritance chain.
LAYER_KINDS: frozenset[str] = frozenset({"base", "environment", "override"})

_PLACEHOLDER = re.compile(r"\$\{([^}]*)\}")
_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ConfigResolutionError(ValueError):
    """Base class for errors raised while resolving a configuration."""


class UnknownLayerError(ConfigResolutionError):
    """A layer (or the layer it extends) is not defined."""

    def __init__(self, name: str) -> None:
        super().__init__(f"unknown configuration layer: {name!r}")
        self.name = name


class InheritanceCycleError(ConfigResolutionError):
    """The ``extends`` chain revisits a layer."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("inheritance cycle: " + " -> ".join(cycle))
        self.cycle = cycle


class UnresolvedVariableError(ConfigResolutionError):
    """One or more ``${NAME}`` placeholders could not be resolved."""

    def __init__(self, unresolved: tuple[tuple[str, str], ...]) -> None:
        details = ", ".join(f"{path}: ${{{name}}}" for path, name in unresolved)
        super().__init__(f"unresolved variables: {details}")
        #: Sorted ``(dotted_path, placeholder_name)`` pairs.
        self.unresolved = unresolved


@dataclass(frozen=True)
class Layer:
    """One named configuration layer, optionally extending another."""

    name: str
    values: Mapping[str, Any]
    extends: str | None = None
    kind: str = "environment"

    def __post_init__(self) -> None:
        if self.kind not in LAYER_KINDS:
            raise ValueError(f"layer {self.name!r}: unknown kind {self.kind!r}")


@dataclass(frozen=True)
class ResolvedConfig:
    """The merged configuration for one target layer."""

    #: Merged values with variables interpolated.
    values: dict[str, Any]
    #: Merged values before interpolation (as written in the layers).
    raw: dict[str, Any]
    #: Dotted leaf path -> name of the layer that set it.
    provenance: dict[str, str]
    #: Layers in merge order, root first.
    chain: tuple[Layer, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class FieldSpec:
    """Expected shape of one configuration value."""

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


@dataclass(frozen=True, order=True)
class SchemaViolation:
    """A resolved value that does not satisfy its :class:`FieldSpec`."""

    path: str
    #: One of ``required``, ``type``, ``enum`` or ``range``.
    rule: str
    message: str


def resolve_chain(layers: Mapping[str, Layer], target: str) -> tuple[Layer, ...]:
    """Return the ``extends`` chain ending at *target*, root first."""
    chain: list[Layer] = []
    seen: list[str] = []
    name: str | None = target
    while name is not None:
        if name in seen:
            raise InheritanceCycleError(tuple(seen[seen.index(name) :]) + (name,))
        if name not in layers:
            raise UnknownLayerError(name)
        seen.append(name)
        layer = layers[name]
        chain.append(layer)
        name = layer.extends
    return tuple(reversed(chain))


def deep_merge(
    base: dict[str, Any],
    overlay: Mapping[str, Any],
    layer: str,
    provenance: dict[str, str],
    prefix: str = "",
) -> None:
    """Merge *overlay* into *base* in place, crediting new leaves to *layer*.

    Nested mappings merge key by key; any other value (including lists)
    replaces what was there, discarding the provenance of a replaced subtree.
    """
    for key, value in overlay.items():
        path = f"{prefix}{key}"
        current = base.get(key)
        if isinstance(value, Mapping) and isinstance(current, dict):
            deep_merge(current, value, layer, provenance, f"{path}.")
            continue
        _forget(provenance, path)
        if isinstance(value, Mapping):
            base[key] = {}
            deep_merge(base[key], value, layer, provenance, f"{path}.")
        else:
            base[key] = copy.deepcopy(value)
            provenance[path] = layer


def _forget(provenance: dict[str, str], path: str) -> None:
    for known in [p for p in provenance if p == path or p.startswith(f"{path}.")]:
        del provenance[known]


def iter_leaves(values: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Yield ``(dotted_path, value)`` for every non-mapping value, sorted."""
    for key in sorted(values, key=str):
        value = values[key]
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            yield from iter_leaves(value, f"{path}.")
        else:
            yield path, value


def interpolate(values: Any, variables: Mapping[str, Any]) -> Any:
    """Return a copy of *values* with ``${NAME}`` placeholders substituted.

    Raises :class:`UnresolvedVariableError` if any placeholder is unknown,
    is not a valid variable name, or is left unterminated.
    """
    unresolved: list[tuple[str, str]] = []
    result = _interpolate(values, variables, "", unresolved)
    if unresolved:
        raise UnresolvedVariableError(tuple(sorted(set(unresolved))))
    return result


def _interpolate(value: Any, variables: Mapping[str, Any], path: str, unresolved: list) -> Any:
    if isinstance(value, Mapping):
        prefix = f"{path}." if path else ""
        return {k: _interpolate(v, variables, f"{prefix}{k}", unresolved) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v, variables, f"{path}[{i}]", unresolved) for i, v in enumerate(value)]
    if not isinstance(value, str):
        return value

    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if _VARIABLE_NAME.fullmatch(name) and name in variables:
            return str(variables[name])
        unresolved.append((path, name))
        return match.group(0)

    if "${" in _PLACEHOLDER.sub("", value):
        unresolved.append((path, "<unterminated>"))
    return _PLACEHOLDER.sub(substitute, value)


def resolve_config(
    layers: Mapping[str, Layer] | list[Layer],
    target: str,
    variables: Mapping[str, Any] | None = None,
) -> ResolvedConfig:
    """Merge the inheritance chain of *target* and interpolate its variables."""
    if not isinstance(layers, Mapping):
        layers = {layer.name: layer for layer in layers}
    chain = resolve_chain(layers, target)
    raw: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer in chain:
        deep_merge(raw, layer.values, layer.name, provenance)
    values = interpolate(raw, variables or {})
    return ResolvedConfig(
        values=values,
        raw=raw,
        provenance=dict(sorted(provenance.items())),
        chain=chain,
    )


_MISSING = object()


def _lookup(values: Mapping[str, Any], path: str) -> Any:
    current: Any = values
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


def validate_schema(values: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> list[SchemaViolation]:
    """Check *values* against *schema*; return violations sorted by path."""
    violations: list[SchemaViolation] = []
    for path, spec in schema.items():
        value = _lookup(values, path)
        if value is _MISSING:
            if spec.required:
                violations.append(SchemaViolation(path, "required", "required key is missing"))
            continue
        violations.extend(_check_value(path, value, spec))
    return sorted(violations)


def _check_value(path: str, value: Any, spec: FieldSpec) -> list[SchemaViolation]:
    if spec.type == "enum":
        if value not in spec.choices:
            allowed = ", ".join(repr(c) for c in spec.choices)
            return [SchemaViolation(path, "enum", f"{value!r} is not one of {allowed}")]
        return []
    if not _is_type(value, spec.type):
        return [SchemaViolation(path, "type", f"expected {spec.type}, got {type(value).__name__}")]
    if spec.type in ("int", "float"):
        if spec.minimum is not None and value < spec.minimum:
            return [SchemaViolation(path, "range", f"{value!r} is below minimum {spec.minimum!r}")]
        if spec.maximum is not None and value > spec.maximum:
            return [SchemaViolation(path, "range", f"{value!r} is above maximum {spec.maximum!r}")]
    return []


def _is_type(value: Any, type_name: str) -> bool:
    if type_name == "bool":
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False
    if type_name == "int":
        return isinstance(value, int)
    if type_name == "float":
        return isinstance(value, (int, float))
    return isinstance(value, str)
