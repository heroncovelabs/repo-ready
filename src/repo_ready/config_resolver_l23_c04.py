"""Resolve multi-environment configuration through layered inheritance.

Layers are named ``ConfigLayer`` values; each may ``extends`` one parent
layer. ``resolve_config(layers, environment, override)`` walks the chain from
the root (typically ``base``) down to ``environment``, deep-merges each layer
in order and finally applies an optional override mapping as the ``override``
layer. Nested mappings merge key by key; any other value (including lists)
replaces what was there. The result records, for every leaf, the dotted key
path and the name of the layer that set it.

``validate_schema`` checks merged values against typed ``FieldSpec`` entries
(str, int, float, bool, enum, numeric range, required) and ``interpolate``
expands ``${VAR}`` references, failing closed on any unresolved or malformed
reference. Only the Python standard library is used and results are fully
deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "FIELD_TYPES",
    "OVERRIDE_LAYER",
    "ConfigLayer",
    "FieldSpec",
    "InheritanceCycleError",
    "ResolvedConfig",
    "SchemaViolation",
    "UnknownLayerError",
    "UnresolvedVariableError",
    "flatten",
    "interpolate",
    "resolve_chain",
    "resolve_config",
    "validate_schema",
]

OVERRIDE_LAYER = "override"
FIELD_TYPES = frozenset({"bool", "enum", "float", "int", "str"})

_PLACEHOLDER = re.compile(r"\$\{([^${}]*)(\})?")
_VARIABLE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class InheritanceCycleError(ValueError):
    """Raised when a layer's ``extends`` chain loops back on itself."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("inheritance cycle: " + " -> ".join(cycle))


class UnknownLayerError(KeyError):
    """Raised when a layer, or the parent it extends, is not defined."""

    def __init__(self, name: str, referenced_by: str | None = None) -> None:
        self.name = name
        self.referenced_by = referenced_by
        detail = f"unknown layer {name!r}"
        if referenced_by is not None:
            detail += f" (extended by {referenced_by!r})"
        super().__init__(detail)


class UnresolvedVariableError(ValueError):
    """Raised when ``${VAR}`` references cannot be resolved.

    ``unresolved`` holds sorted ``(dotted_path, variable)`` pairs.
    """

    def __init__(self, unresolved: tuple[tuple[str, str], ...]) -> None:
        self.unresolved = unresolved
        details = ", ".join(f"{path}: ${{{name}}}" for path, name in unresolved)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class ConfigLayer:
    """A named layer's values and the name of the layer it extends, if any."""

    values: Mapping[str, Any]
    extends: str | None = None


@dataclass(frozen=True)
class ResolvedConfig:
    """Merged values, leaf provenance (dotted path -> layer) and the applied layer order."""

    values: dict[str, Any]
    provenance: dict[str, str]
    chain: tuple[str, ...]


@dataclass(frozen=True)
class FieldSpec:
    """Schema entry for one dotted key path.

    ``type`` is one of ``FIELD_TYPES``; ``choices`` applies to ``enum`` and
    ``minimum``/``maximum`` (inclusive) to ``int`` and ``float``.
    """

    type: str
    required: bool = False
    choices: tuple[Any, ...] = field(default_factory=tuple)
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in FIELD_TYPES:
            raise ValueError(f"unsupported field type {self.type!r}")
        if self.type == "enum" and not self.choices:
            raise ValueError("enum fields need at least one choice")


@dataclass(frozen=True)
class SchemaViolation:
    """One schema problem; ``code`` is missing-required, type-mismatch, enum-mismatch or out-of-range."""

    path: str
    code: str
    message: str


def resolve_chain(layers: Mapping[str, ConfigLayer], name: str) -> tuple[str, ...]:
    """Return layer names from the root ancestor down to ``name``."""
    if name not in layers:
        raise UnknownLayerError(name)
    chain: list[str] = []
    current: str | None = name
    while current is not None:
        if current in chain:
            loop = chain[chain.index(current) :] + [current]
            raise InheritanceCycleError(tuple(loop))
        chain.append(current)
        parent = layers[current].extends
        if parent is not None and parent not in layers:
            raise UnknownLayerError(parent, referenced_by=current)
        current = parent
    return tuple(reversed(chain))


def resolve_config(
    layers: Mapping[str, ConfigLayer],
    environment: str,
    override: Mapping[str, Any] | None = None,
) -> ResolvedConfig:
    """Deep-merge the inheritance chain of ``environment`` then ``override``."""
    chain = resolve_chain(layers, environment)
    sources: list[tuple[str, Mapping[str, Any]]] = [(name, layers[name].values) for name in chain]
    if override is not None:
        sources.append((OVERRIDE_LAYER, override))
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer_name, layer_values in sources:
        _merge_into(values, layer_values, layer_name, provenance, prefix="")
    return ResolvedConfig(
        values=values,
        provenance=dict(sorted(provenance.items())),
        chain=tuple(name for name, _ in sources),
    )


def flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Map every leaf's dotted key path to its value, sorted by path."""
    leaves: dict[str, Any] = {}
    for key, value in values.items():
        path = _join(prefix, key)
        if isinstance(value, Mapping) and value:
            leaves.update(flatten(value, path))
        else:
            leaves[path] = value
    return dict(sorted(leaves.items()))


def interpolate(values: Mapping[str, Any], variables: Mapping[str, Any]) -> dict[str, Any]:
    """Expand ``${VAR}`` in every string leaf; raise if any reference is unresolved."""
    unresolved: list[tuple[str, str]] = []
    result = _interpolate_mapping(values, variables, "", unresolved)
    if unresolved:
        raise UnresolvedVariableError(tuple(sorted(set(unresolved))))
    return result


def validate_schema(values: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> list[SchemaViolation]:
    """Check ``values`` against ``schema`` (dotted path -> spec); violations sorted by path and code."""
    leaves = flatten(values)
    violations: list[SchemaViolation] = []
    for path, spec in schema.items():
        if path not in leaves:
            if spec.required:
                violations.append(SchemaViolation(path, "missing-required", f"required key {path} is missing"))
            continue
        violations.extend(_check_field(path, leaves[path], spec))
    return sorted(violations, key=lambda item: (item.path, item.code))


def _join(prefix: str, key: Any) -> str:
    return f"{prefix}.{key}" if prefix else str(key)


def _merge_into(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    provenance: dict[str, str],
    prefix: str,
) -> None:
    for key, value in source.items():
        path = _join(prefix, key)
        existing = target.get(key)
        if isinstance(value, Mapping) and isinstance(existing, dict):
            provenance.pop(path, None)
            _merge_into(existing, value, layer, provenance, path)
            if not existing:
                provenance[path] = layer
            continue
        _drop_provenance(provenance, path)
        if isinstance(value, Mapping):
            target[key] = {}
            _merge_into(target[key], value, layer, provenance, path)
            if not value:
                provenance[path] = layer
        else:
            target[key] = value
            provenance[path] = layer


def _drop_provenance(provenance: dict[str, str], path: str) -> None:
    for recorded in [p for p in provenance if p == path or p.startswith(path + ".")]:
        del provenance[recorded]


def _interpolate_mapping(
    values: Mapping[str, Any],
    variables: Mapping[str, Any],
    prefix: str,
    unresolved: list[tuple[str, str]],
) -> dict[str, Any]:
    return {key: _interpolate_value(value, variables, _join(prefix, key), unresolved) for key, value in values.items()}


def _interpolate_value(value: Any, variables: Mapping[str, Any], path: str, unresolved: list[tuple[str, str]]) -> Any:
    if isinstance(value, Mapping):
        return _interpolate_mapping(value, variables, path, unresolved)
    if isinstance(value, list):
        return [_interpolate_value(item, variables, f"{path}[{index}]", unresolved) for index, item in enumerate(value)]
    if not isinstance(value, str):
        return value

    def substitute(match: re.Match[str]) -> str:
        name, closed = match.group(1), match.group(2)
        if closed is None or not _VARIABLE_NAME.match(name) or name not in variables:
            unresolved.append((path, name))
            return match.group(0)
        return str(variables[name])

    return _PLACEHOLDER.sub(substitute, value)


def _check_field(path: str, value: Any, spec: FieldSpec) -> list[SchemaViolation]:
    if spec.type == "enum":
        if value not in spec.choices:
            allowed = ", ".join(repr(choice) for choice in spec.choices)
            return [SchemaViolation(path, "enum-mismatch", f"{path}={value!r} is not one of {allowed}")]
        return []
    if not _matches_type(value, spec.type):
        return [SchemaViolation(path, "type-mismatch", f"{path} expects {spec.type}, got {type(value).__name__}")]
    if spec.type in ("int", "float"):
        too_low = spec.minimum is not None and value < spec.minimum
        too_high = spec.maximum is not None and value > spec.maximum
        if too_low or too_high:
            bounds = f"[{'-inf' if spec.minimum is None else spec.minimum}, {'inf' if spec.maximum is None else spec.maximum}]"
            return [SchemaViolation(path, "out-of-range", f"{path}={value!r} is outside {bounds}")]
    return []


def _matches_type(value: Any, type_name: str) -> bool:
    if type_name == "bool":
        return isinstance(value, bool)
    if type_name == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_name == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, str)
