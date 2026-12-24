"""Resolve multi-environment configuration through layered inheritance.

A configuration is described by named :class:`ConfigLayer` objects.  Each
layer may ``extends`` one parent layer, which gives chains such as
``base -> production -> production-override``.  :func:`resolve_chain` walks
the ``extends`` links from a target layer back to its root, failing with
:class:`InheritanceCycleError` when a layer is reached twice and with
:class:`UnknownLayerError` when a parent is not defined.

:func:`merge_layers` deep-merges the chain from root to target: nested
mappings are merged key by key, while any other value (scalars and lists
alike) replaces what an ancestor set.  Every leaf value is tracked in a
provenance map from its dotted key path (``"db.pool.size"``) to the name of
the layer that last set it.  Keys must therefore be non-empty strings without
dots.  Empty mappings are kept in the values but, holding no leaf, have no
provenance entry.

:func:`resolve_config` additionally substitutes ``${VAR}`` references in
string values (also inside lists) from a variables mapping and validates the
result against an optional schema.  Interpolation is fail-closed: any
reference without a variable raises :class:`InterpolationError` naming every
unresolved path and variable.  Schema validation is strict and never coerces
values; violations raise :class:`SchemaValidationError`, while
:func:`validate_config` returns them for callers that prefer a report.

Only the standard library is used.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ConfigError",
    "ConfigLayer",
    "FieldSpec",
    "InheritanceCycleError",
    "InterpolationError",
    "ResolvedConfig",
    "SchemaValidationError",
    "SchemaViolation",
    "UnknownLayerError",
    "deep_merge",
    "find_path",
    "index_layers",
    "interpolate",
    "iter_leaves",
    "merge_layers",
    "resolve_chain",
    "resolve_config",
    "validate_config",
]

FIELD_TYPES = ("str", "int", "float", "bool", "enum")

_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigError(ValueError):
    """Base class for configuration resolution errors."""


class UnknownLayerError(ConfigError):
    """A target or ``extends`` parent names a layer that is not defined."""


class InheritanceCycleError(ConfigError):
    """The ``extends`` links of a layer loop back onto themselves."""

    def __init__(self, cycle: Sequence[str]) -> None:
        self.cycle = tuple(cycle)
        super().__init__("inheritance cycle: " + " -> ".join(self.cycle))


class InterpolationError(ConfigError):
    """One or more ``${VAR}`` references have no variable (fail-closed)."""

    def __init__(self, unresolved: Iterable[tuple[str, str]]) -> None:
        self.unresolved = tuple(sorted(set(unresolved)))
        details = ", ".join(f"{path}: ${{{var}}}" for path, var in self.unresolved)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class SchemaViolation:
    """One schema rule broken by the value at dotted ``path``."""

    path: str
    message: str


class SchemaValidationError(ConfigError):
    """The resolved configuration does not satisfy its schema."""

    def __init__(self, violations: Sequence[SchemaViolation]) -> None:
        self.violations = tuple(violations)
        details = "; ".join(f"{v.path}: {v.message}" for v in self.violations)
        super().__init__(f"schema validation failed: {details}")


@dataclass(frozen=True)
class ConfigLayer:
    """A named configuration mapping that optionally extends a parent layer."""

    name: str
    data: Mapping[str, Any]
    extends: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ConfigError("layer name must be a non-empty string")
        if not isinstance(self.data, Mapping):
            raise ConfigError(f"layer {self.name!r} data must be a mapping")


@dataclass(frozen=True)
class FieldSpec:
    """Schema rule for one dotted key path.

    ``type`` is one of ``"str"``, ``"int"``, ``"float"``, ``"bool"`` or
    ``"enum"``.  ``choices`` lists the allowed values of an enum field;
    ``minimum`` and ``maximum`` bound an int or float field inclusively.
    Booleans are never accepted as numbers; ints are accepted as floats.
    """

    type: str
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in FIELD_TYPES:
            raise ValueError(f"unknown field type: {self.type!r}")
        if (self.type == "enum") != bool(self.choices):
            raise ValueError("choices are required for, and only allowed on, enum fields")
        has_range = self.minimum is not None or self.maximum is not None
        if has_range and self.type not in ("int", "float"):
            raise ValueError("minimum/maximum are only allowed on int and float fields")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("minimum must not exceed maximum")


@dataclass(frozen=True)
class ResolvedConfig:
    """Merged configuration for ``target`` with per-leaf layer provenance."""

    target: str
    chain: tuple[str, ...]
    values: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, str] = field(default_factory=dict)


def index_layers(layers: Iterable[ConfigLayer]) -> dict[str, ConfigLayer]:
    """Return layers keyed by name, rejecting duplicate names."""
    indexed: dict[str, ConfigLayer] = {}
    for layer in layers:
        if layer.name in indexed:
            raise ConfigError(f"duplicate layer name: {layer.name!r}")
        indexed[layer.name] = layer
    return indexed


def resolve_chain(layers: Iterable[ConfigLayer], target: str) -> tuple[str, ...]:
    """Return the inheritance chain of ``target`` ordered from root to target."""
    indexed = index_layers(layers)
    chain: list[str] = []
    current: str | None = target
    while current is not None:
        if current in chain:
            start = chain.index(current)
            raise InheritanceCycleError([*chain[start:], current])
        layer = indexed.get(current)
        if layer is None:
            referrer = f" (extended by {chain[-1]!r})" if chain else ""
            raise UnknownLayerError(f"unknown layer {current!r}{referrer}")
        chain.append(current)
        current = layer.extends
    return tuple(reversed(chain))


def deep_merge(layers: Sequence[ConfigLayer]) -> tuple[dict[str, Any], dict[str, str]]:
    """Deep-merge ``layers`` in the given order, ignoring ``extends``.

    Returns the merged values and the provenance map of every leaf path.
    """
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer in layers:
        _merge_into(values, layer.data, layer.name, "", provenance)
    return values, provenance


def merge_layers(layers: Iterable[ConfigLayer], target: str) -> ResolvedConfig:
    """Deep-merge the inheritance chain of ``target`` without interpolation."""
    indexed = index_layers(layers)
    chain = resolve_chain(indexed.values(), target)
    values, provenance = deep_merge([indexed[name] for name in chain])
    return ResolvedConfig(target, chain, values, provenance)


def resolve_config(
    layers: Iterable[ConfigLayer],
    target: str,
    *,
    variables: Mapping[str, str] | None = None,
    schema: Mapping[str, FieldSpec] | None = None,
) -> ResolvedConfig:
    """Merge, interpolate and validate the configuration of ``target``."""
    merged = merge_layers(layers, target)
    values = interpolate(merged.values, variables or {})
    if schema:
        violations = validate_config(values, schema)
        if violations:
            raise SchemaValidationError(violations)
    return ResolvedConfig(merged.target, merged.chain, values, merged.provenance)


def interpolate(values: Mapping[str, Any], variables: Mapping[str, str]) -> dict[str, Any]:
    """Return a copy of ``values`` with ``${VAR}`` references substituted.

    Raises :class:`InterpolationError` listing every unresolved reference.
    """
    unresolved: list[tuple[str, str]] = []

    def substitute(value: Any, path: str) -> Any:
        if isinstance(value, str):
            missing = [name for name in _VAR_RE.findall(value) if name not in variables]
            unresolved.extend((path, name) for name in missing)
            if missing:
                return value
            return _VAR_RE.sub(lambda match: str(variables[match.group(1)]), value)
        if isinstance(value, Mapping):
            return {key: substitute(item, _join(path, key)) for key, item in value.items()}
        if isinstance(value, list):
            return [substitute(item, f"{path}[{index}]") for index, item in enumerate(value)]
        return copy.deepcopy(value)

    result = substitute(values, "")
    if unresolved:
        raise InterpolationError(unresolved)
    return result


def validate_config(
    values: Mapping[str, Any], schema: Mapping[str, FieldSpec]
) -> tuple[SchemaViolation, ...]:
    """Return schema violations of ``values`` sorted by path then message."""
    violations: list[SchemaViolation] = []
    for path, spec in schema.items():
        found, value = find_path(values, path)
        if not found:
            if spec.required:
                violations.append(SchemaViolation(path, "required key is missing"))
            continue
        message = _check_field(value, spec)
        if message:
            violations.append(SchemaViolation(path, message))
    return tuple(sorted(violations, key=lambda v: (v.path, v.message)))


def find_path(values: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    """Return ``(True, value)`` for the dotted ``path`` or ``(False, None)``."""
    current: Any = values
    for key in path.split("."):
        if not isinstance(current, Mapping) or key not in current:
            return False, None
        current = current[key]
    return True, current


def iter_leaves(values: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Yield ``(dotted_path, value)`` for every non-mapping leaf of ``values``."""
    for key, value in values.items():
        path = _join(prefix, key)
        if isinstance(value, Mapping):
            yield from iter_leaves(value, path)
        else:
            yield path, value


def _join(prefix: str, key: str) -> str:
    return f"{prefix}.{key}" if prefix else key


def _merge_into(
    dest: dict[str, Any],
    src: Mapping[str, Any],
    layer: str,
    prefix: str,
    provenance: dict[str, str],
) -> None:
    for key, value in src.items():
        if not isinstance(key, str) or not key or "." in key:
            raise ConfigError(
                f"layer {layer!r} has invalid key {key!r} under {prefix or '<root>'!r}: "
                "keys must be non-empty strings without dots"
            )
        path = _join(prefix, key)
        if isinstance(value, Mapping):
            if not isinstance(dest.get(key), dict):
                _drop_provenance(provenance, path)
                dest[key] = {}
            _merge_into(dest[key], value, layer, path, provenance)
        else:
            _drop_provenance(provenance, path)
            dest[key] = copy.deepcopy(value)
            provenance[path] = layer


def _drop_provenance(provenance: dict[str, str], path: str) -> None:
    nested = path + "."
    for key in [k for k in provenance if k == path or k.startswith(nested)]:
        del provenance[key]


def _check_field(value: Any, spec: FieldSpec) -> str | None:
    if spec.type == "enum":
        if value not in spec.choices:
            return f"expected one of {list(spec.choices)!r}, got {value!r}"
        return None
    if not _matches_type(value, spec.type):
        return f"expected {spec.type}, got {type(value).__name__}"
    if spec.minimum is not None and value < spec.minimum:
        return f"value {value!r} is below minimum {spec.minimum!r}"
    if spec.maximum is not None and value > spec.maximum:
        return f"value {value!r} is above maximum {spec.maximum!r}"
    return None


def _matches_type(value: Any, type_name: str) -> bool:
    if type_name == "bool":
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False
    if type_name == "int":
        return isinstance(value, int)
    if type_name == "float":
        return isinstance(value, (int, float))
    return isinstance(value, str)
