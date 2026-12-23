"""Resolve multi-environment configuration through layered inheritance.

Configuration is described as named :class:`Layer` objects.  A layer may
declare a ``parent``; following parents from an environment layer up to a
root gives the inheritance chain (``base -> ... -> environment``).  An optional
override layer is applied last.  Layers are deep-merged in that order:

- mappings merge key by key, recursively;
- any other value (scalars and lists alike) replaces what was there before.

Every leaf value (a non-mapping value) keeps its *provenance*: the name of the
layer that last set it, keyed by its dotted path (``"db.pool.size"``).  Keys
must therefore be non-empty strings without dots.

String leaves may reference variables as ``${NAME}``.  Interpolation fails
closed: any unknown or malformed reference raises
:class:`UnresolvedVariableError` listing every offending path, never leaving a
placeholder in the output.

:func:`validate_schema` checks resolved values against typed :class:`Field`
declarations (``str``, ``int``, ``float``, ``bool``, ``enum``; optional
numeric range and ``required`` flag) and returns sorted violations.

Only the standard library is used.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ConfigError",
    "Field",
    "InheritanceCycleError",
    "Layer",
    "MergedConfig",
    "ResolvedConfig",
    "SchemaViolation",
    "UnresolvedVariableError",
    "get_path",
    "inheritance_chain",
    "interpolate",
    "merge_layers",
    "resolve_config",
    "validate_schema",
]

FIELD_TYPES = ("str", "int", "float", "bool", "enum")

_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigError(ValueError):
    """Raised for invalid layers, keys or schema declarations."""


class InheritanceCycleError(ConfigError):
    """Raised when following layer parents revisits a layer."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("inheritance cycle: " + " -> ".join(cycle))


class UnresolvedVariableError(ConfigError):
    """Raised when a ``${NAME}`` reference cannot be resolved.

    ``unresolved`` holds sorted ``(path, reference)`` pairs for every failure.
    """

    def __init__(self, unresolved: tuple[tuple[str, str], ...]) -> None:
        self.unresolved = unresolved
        details = ", ".join(f"{path}: {ref}" for path, ref in unresolved)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class Layer:
    """A named configuration layer, optionally inheriting from ``parent``."""

    name: str
    values: Mapping[str, Any]
    parent: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ConfigError("layer name must be a non-empty string")
        if not isinstance(self.values, Mapping):
            raise ConfigError(f"layer {self.name!r} values must be a mapping")


@dataclass(frozen=True)
class MergedConfig:
    """Deep-merged values with the layer that set each dotted leaf path."""

    values: dict[str, Any]
    provenance: dict[str, str]


@dataclass(frozen=True)
class ResolvedConfig:
    """Fully resolved configuration.

    ``chain`` lists the applied layer names in merge order (override last);
    ``raw`` holds the merged values before interpolation.
    """

    values: dict[str, Any]
    provenance: dict[str, str]
    chain: tuple[str, ...]
    raw: dict[str, Any] = field(repr=False)


@dataclass(frozen=True)
class Field:
    """Typed declaration for one dotted configuration path."""

    type: str
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in FIELD_TYPES:
            raise ConfigError(f"unknown field type: {self.type!r}")
        if self.type == "enum" and not self.choices:
            raise ConfigError("enum field needs choices")
        if self.type != "enum" and self.choices:
            raise ConfigError("choices are only valid for enum fields")
        has_range = self.minimum is not None or self.maximum is not None
        if has_range and self.type not in ("int", "float"):
            raise ConfigError("range bounds are only valid for int and float fields")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ConfigError("field minimum exceeds maximum")


@dataclass(frozen=True)
class SchemaViolation:
    """One schema failure; ``kind`` is ``missing``, ``type``, ``enum`` or ``range``."""

    path: str
    kind: str
    message: str


def inheritance_chain(layers: Iterable[Layer], name: str) -> tuple[str, ...]:
    """Return layer names from the root ancestor down to ``name``.

    Raises :class:`InheritanceCycleError` when parents loop and
    :class:`ConfigError` for unknown or duplicate layer names.
    """
    by_name = _index_layers(layers)
    chain: list[str] = []
    current: str | None = name
    while current is not None:
        if current in chain:
            start = chain.index(current)
            raise InheritanceCycleError((*chain[start:], current))
        if current not in by_name:
            raise ConfigError(f"unknown layer: {current!r}")
        chain.append(current)
        current = by_name[current].parent
    return tuple(reversed(chain))


def merge_layers(layers: Iterable[Layer]) -> MergedConfig:
    """Deep-merge ``layers`` in order, tracking the layer behind each leaf."""
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer in layers:
        _merge_into(values, layer.values, "", layer.name, provenance)
    return MergedConfig(values, dict(sorted(provenance.items())))


def interpolate(values: Mapping[str, Any], variables: Mapping[str, str]) -> dict[str, Any]:
    """Return a copy of ``values`` with every ``${NAME}`` substituted.

    Raises :class:`UnresolvedVariableError` if any reference is unknown or
    malformed (for example ``${bad-name}`` or an unclosed ``${``).
    """
    unresolved: list[tuple[str, str]] = []
    result = _interpolate_value(values, "", variables, unresolved)
    if unresolved:
        raise UnresolvedVariableError(tuple(sorted(unresolved)))
    return result


def resolve_config(
    layers: Iterable[Layer],
    environment: str,
    *,
    override: Layer | None = None,
    variables: Mapping[str, str] | None = None,
) -> ResolvedConfig:
    """Merge the inheritance chain of ``environment`` plus ``override``.

    The override layer is applied last; its ``parent`` must be ``None`` and its
    name must not collide with a layer in the chain.
    """
    layers = tuple(layers)
    by_name = _index_layers(layers)
    applied = [by_name[name] for name in inheritance_chain(layers, environment)]
    if override is not None:
        if override.parent is not None:
            raise ConfigError("override layer must not declare a parent")
        if override.name in by_name:
            raise ConfigError(f"override layer name collides with layer {override.name!r}")
        applied.append(override)
    merged = merge_layers(applied)
    return ResolvedConfig(
        values=interpolate(merged.values, variables or {}),
        provenance=merged.provenance,
        chain=tuple(layer.name for layer in applied),
        raw=merged.values,
    )


def get_path(values: Mapping[str, Any], path: str) -> Any:
    """Return the value at dotted ``path``; raise ``KeyError`` if absent."""
    current: Any = values
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise KeyError(path)
        current = current[part]
    return current


def validate_schema(
    values: Mapping[str, Any], schema: Mapping[str, Field]
) -> tuple[SchemaViolation, ...]:
    """Check ``values`` against ``schema``; return violations sorted by path."""
    violations: list[SchemaViolation] = []
    for path, spec in schema.items():
        try:
            value = get_path(values, path)
        except KeyError:
            if spec.required:
                violations.append(SchemaViolation(path, "missing", "required key is missing"))
            continue
        violation = _check_field(path, value, spec)
        if violation is not None:
            violations.append(violation)
    return tuple(sorted(violations, key=lambda v: (v.path, v.kind)))


def _index_layers(layers: Iterable[Layer]) -> dict[str, Layer]:
    by_name: dict[str, Layer] = {}
    for layer in layers:
        if layer.name in by_name:
            raise ConfigError(f"duplicate layer name: {layer.name!r}")
        by_name[layer.name] = layer
    return by_name


def _join(prefix: str, key: object) -> str:
    if not isinstance(key, str) or not key or "." in key:
        raise ConfigError(f"invalid configuration key {key!r} under {prefix or '<root>'!r}")
    return f"{prefix}.{key}" if prefix else key


def _drop_subtree(provenance: dict[str, str], path: str) -> None:
    nested = path + "."
    for key in [k for k in provenance if k == path or k.startswith(nested)]:
        del provenance[key]


def _merge_into(
    target: dict[str, Any],
    source: Mapping[str, Any],
    prefix: str,
    layer: str,
    provenance: dict[str, str],
) -> None:
    for key, value in source.items():
        path = _join(prefix, key)
        if isinstance(value, Mapping):
            existing = target.get(key)
            if not isinstance(existing, dict):
                _drop_subtree(provenance, path)
                existing = target[key] = {}
            _merge_into(existing, value, path, layer, provenance)
        else:
            _drop_subtree(provenance, path)
            target[key] = copy.deepcopy(value)
            provenance[path] = layer


def _interpolate_value(
    value: Any, path: str, variables: Mapping[str, str], unresolved: list[tuple[str, str]]
) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _interpolate_value(item, f"{path}.{key}" if path else key, variables, unresolved)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _interpolate_value(item, f"{path}[{index}]", variables, unresolved)
            for index, item in enumerate(value)
        ]
    if not isinstance(value, str):
        return value

    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in variables:
            unresolved.append((path, match.group(0)))
            return match.group(0)
        return str(variables[name])

    leftover = _VARIABLE.sub("", value)
    if "${" in leftover:
        unresolved.append((path, leftover[leftover.index("${") :]))
    return _VARIABLE.sub(substitute, value)


def _check_field(path: str, value: Any, spec: Field) -> SchemaViolation | None:
    if spec.type == "enum":
        if value not in spec.choices:
            allowed = ", ".join(repr(choice) for choice in spec.choices)
            return SchemaViolation(path, "enum", f"{value!r} is not one of {allowed}")
        return None
    if not _is_type(value, spec.type):
        return SchemaViolation(path, "type", f"expected {spec.type}, got {type(value).__name__}")
    if spec.minimum is not None and value < spec.minimum:
        return SchemaViolation(path, "range", f"{value!r} is below minimum {spec.minimum!r}")
    if spec.maximum is not None and value > spec.maximum:
        return SchemaViolation(path, "range", f"{value!r} is above maximum {spec.maximum!r}")
    return None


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
