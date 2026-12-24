"""Resolve layered, multi-environment configuration with provenance.

Pure standard library.  Configuration lives in named layers, each a mapping
that may name its parent under the ``extends`` key, for example::

    {"base": {"db": {"host": "localhost", "port": 5432}},
     "production": {"extends": "base", "db": {"host": "db.internal"}},
     "hotfix": {"extends": "production", "db": {"port": 6432}}}

:func:`resolve_layers` walks the ``extends`` chain of a target layer (raising
:class:`InheritanceCycleError` on a loop) and deep-merges it root first, so the
usual stack is ``base -> environment -> override``.  Nested mappings merge key
by key; any other value (scalars, lists) replaces what was below it.  The
result records, for every leaf's dotted path, the name of the layer that set
it.

:func:`interpolate` substitutes ``${VAR}`` references in string values and is
fail-closed: every unknown or malformed reference is collected and reported in
one :class:`UnresolvedVariableError`.  :func:`validate_schema` checks resolved
values against :class:`FieldSpec` entries (``str``, ``int``, ``float``,
``bool``, ``enum``, numeric ranges and required keys).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "EXTENDS_KEY",
    "ConfigError",
    "FieldSpec",
    "InheritanceCycleError",
    "ResolvedConfig",
    "SchemaViolation",
    "UnknownLayerError",
    "UnresolvedVariableError",
    "flatten",
    "interpolate",
    "lookup",
    "merge_layers",
    "resolve_chain",
    "resolve_layers",
    "validate_schema",
]

#: Layer key naming the parent layer; it is never part of the merged values.
EXTENDS_KEY = "extends"

_REFERENCE = re.compile(r"\$\{([^}]*)\}")
_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_FIELD_TYPES = frozenset({"str", "int", "float", "bool", "enum"})


class ConfigError(ValueError):
    """Base class for configuration resolution errors."""


class UnknownLayerError(ConfigError):
    """A target or ``extends`` reference names a layer that does not exist."""


class InheritanceCycleError(ConfigError):
    """The ``extends`` chain loops back on itself."""

    def __init__(self, cycle: list[str]) -> None:
        self.cycle = tuple(cycle)
        super().__init__("inheritance cycle: " + " -> ".join(self.cycle))


class UnresolvedVariableError(ConfigError):
    """One or more ``${VAR}`` references could not be resolved."""

    def __init__(self, missing: list[tuple[str, str]]) -> None:
        #: Sorted ``(dotted path, variable name)`` pairs.
        self.missing = tuple(sorted(missing))
        details = ", ".join(f"{path}: ${{{name}}}" for path, name in self.missing)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class ResolvedConfig:
    """Merged values, the layer chain (root first) and per-leaf provenance."""

    values: dict[str, Any]
    chain: tuple[str, ...]
    provenance: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class FieldSpec:
    """Expected type and constraints for one dotted configuration key."""

    type: str
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in _FIELD_TYPES:
            raise ValueError(f"unknown field type {self.type!r}")
        if self.type == "enum" and not self.choices:
            raise ValueError("enum fields need at least one choice")


@dataclass(frozen=True, order=True)
class SchemaViolation:
    """A resolved value that breaks its :class:`FieldSpec`."""

    path: str
    kind: str  # "required", "type", "enum" or "range"
    message: str


def resolve_chain(layers: Mapping[str, Mapping[str, Any]], target: str) -> tuple[str, ...]:
    """Return the ``extends`` chain of *target*, root layer first."""
    chain: list[str] = []
    current: str | None = target
    while current is not None:
        if current in chain:
            raise InheritanceCycleError(chain[chain.index(current) :] + [current])
        if current not in layers:
            raise UnknownLayerError(f"unknown layer {current!r}")
        chain.append(current)
        parent = layers[current].get(EXTENDS_KEY)
        if parent is not None and not isinstance(parent, str):
            raise ConfigError(f"layer {current!r}: {EXTENDS_KEY!r} must be a layer name")
        current = parent
    return tuple(reversed(chain))


def merge_layers(ordered: list[tuple[str, Mapping[str, Any]]]) -> ResolvedConfig:
    """Deep-merge ``(name, data)`` layers in order, later layers winning."""
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for name, data in ordered:
        body = {key: value for key, value in data.items() if key != EXTENDS_KEY}
        _merge_into(values, body, name, "", provenance)
    return ResolvedConfig(
        values=values,
        chain=tuple(name for name, _ in ordered),
        provenance=dict(sorted(provenance.items())),
    )


def resolve_layers(layers: Mapping[str, Mapping[str, Any]], target: str) -> ResolvedConfig:
    """Resolve *target* by merging its whole ``extends`` chain."""
    chain = resolve_chain(layers, target)
    return merge_layers([(name, layers[name]) for name in chain])


def flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Map every leaf's dotted path to its value; lists count as leaves."""
    leaves: dict[str, Any] = {}
    for key, value in values.items():
        path = _join(prefix, key)
        if isinstance(value, Mapping):
            leaves.update(flatten(value, path))
        else:
            leaves[path] = value
    return leaves


def lookup(values: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    """Return ``(found, value)`` for a dotted *path* in nested *values*."""
    current: Any = values
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return False, None
        current = current[part]
    return True, current


def interpolate(values: Mapping[str, Any], variables: Mapping[str, str]) -> dict[str, Any]:
    """Return a copy of *values* with ``${VAR}`` references substituted.

    Raises :class:`UnresolvedVariableError` listing every reference whose name
    is missing from *variables* or is not a valid variable name.
    """
    missing: list[tuple[str, str]] = []
    result = _interpolate_value(values, variables, "", missing)
    if missing:
        raise UnresolvedVariableError(missing)
    return result


def validate_schema(
    values: Mapping[str, Any], schema: Mapping[str, FieldSpec]
) -> list[SchemaViolation]:
    """Check *values* against *schema*, returning violations sorted by path."""
    violations: list[SchemaViolation] = []
    for path, spec in schema.items():
        found, value = lookup(values, path)
        if not found:
            if spec.required:
                violations.append(SchemaViolation(path, "required", "required key is missing"))
            continue
        violations.extend(_check_field(path, value, spec))
    return sorted(violations)


def _merge_into(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    prefix: str,
    provenance: dict[str, str],
) -> None:
    for key, value in source.items():
        path = _join(prefix, key)
        if isinstance(value, Mapping):
            existing = target.get(key)
            if not isinstance(existing, dict):
                _drop_subtree(provenance, path)
                existing = target[key] = {}
            _merge_into(existing, value, layer, path, provenance)
        else:
            _drop_subtree(provenance, path)
            target[key] = list(value) if isinstance(value, list) else value
            provenance[path] = layer


def _drop_subtree(provenance: dict[str, str], path: str) -> None:
    for existing in [p for p in provenance if p == path or p.startswith(path + ".")]:
        del provenance[existing]


def _join(prefix: str, key: Any) -> str:
    return f"{prefix}.{key}" if prefix else str(key)


def _interpolate_value(
    value: Any, variables: Mapping[str, str], path: str, missing: list[tuple[str, str]]
) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _interpolate_value(item, variables, _join(path, key), missing)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _interpolate_value(item, variables, _join(path, index), missing)
            for index, item in enumerate(value)
        ]
    if not isinstance(value, str):
        return value

    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if _VARIABLE_NAME.fullmatch(name) and name in variables:
            return str(variables[name])
        missing.append((path, name))
        return match.group(0)

    return _REFERENCE.sub(substitute, value)


def _check_field(path: str, value: Any, spec: FieldSpec) -> list[SchemaViolation]:
    if spec.type == "enum":
        if value not in spec.choices:
            allowed = ", ".join(repr(choice) for choice in spec.choices)
            return [SchemaViolation(path, "enum", f"{value!r} is not one of {allowed}")]
        return []
    if not _has_type(value, spec.type):
        return [SchemaViolation(path, "type", f"expected {spec.type}, got {type(value).__name__}")]
    if spec.type not in ("int", "float"):
        return []
    if spec.minimum is not None and value < spec.minimum:
        return [SchemaViolation(path, "range", f"{value!r} is below minimum {spec.minimum!r}")]
    if spec.maximum is not None and value > spec.maximum:
        return [SchemaViolation(path, "range", f"{value!r} is above maximum {spec.maximum!r}")]
    return []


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
