"""Resolve multi-environment configuration through layered inheritance.

A configuration is described by named :class:`Layer` objects.  Each layer may
``extends`` one parent layer, so a typical chain is ``base -> environment ->
override``.  :func:`resolve_chain` walks the ``extends`` links from a target
layer back to its root and raises :class:`InheritanceCycleError` when a layer
is reached twice.

:func:`merge_layers` deep-merges the chain root first: nested mappings merge
key by key while any other value (scalars and lists alike) replaces what lower
layers set.  Alongside the merged values it records provenance, mapping every
leaf's dotted key path (``"db.pool.size"``) to the name of the layer that set
it last.

:func:`interpolate` substitutes ``${VAR}`` references in string values and
fails closed: any unknown variable, malformed reference or unterminated
``${`` raises :class:`UnresolvedVariableError` listing every offending path.

:func:`validate` checks resolved values against a schema of dotted paths to
:class:`FieldSpec` entries (``str``, ``int``, ``float``, ``bool`` and
``enum`` types, an optional inclusive numeric range and a required flag) and
returns :class:`SchemaIssue` records sorted by path.

Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "FIELD_TYPES",
    "ConfigResolutionError",
    "FieldSpec",
    "InheritanceCycleError",
    "Layer",
    "ResolvedConfig",
    "SchemaIssue",
    "UnresolvedVariableError",
    "get_path",
    "interpolate",
    "iter_leaves",
    "merge_layers",
    "resolve",
    "resolve_chain",
    "validate",
]

FIELD_TYPES = ("str", "int", "float", "bool", "enum")

_REFERENCE = re.compile(r"\$\{([^}]*)\}")
_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MISSING = object()


class ConfigResolutionError(ValueError):
    """Base class for configuration resolution failures."""


class InheritanceCycleError(ConfigResolutionError):
    """Raised when ``extends`` links loop back to an already visited layer.

    ``cycle`` lists the layer names along the loop, starting and ending with
    the repeated layer.
    """

    def __init__(self, cycle: Sequence[str]) -> None:
        self.cycle = tuple(cycle)
        super().__init__("inheritance cycle: " + " -> ".join(self.cycle))


class UnresolvedVariableError(ConfigResolutionError):
    """Raised when ``${VAR}`` references cannot be resolved.

    ``problems`` holds sorted ``(dotted_path, reference)`` pairs, one per
    offending reference.
    """

    def __init__(self, problems: Sequence[tuple[str, str]]) -> None:
        self.problems = tuple(sorted(set(problems)))
        details = ", ".join(f"{path}: {ref}" for path, ref in self.problems)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class Layer:
    """One named configuration layer, optionally extending a parent layer."""

    name: str
    values: Mapping[str, Any]
    extends: str | None = None


@dataclass(frozen=True)
class ResolvedConfig:
    """Merged values plus the layer that set each leaf, keyed by dotted path."""

    chain: tuple[str, ...]
    values: dict[str, Any]
    provenance: dict[str, str]


@dataclass(frozen=True)
class FieldSpec:
    """Schema entry for one dotted key path.

    ``minimum`` and ``maximum`` bound ``int`` and ``float`` values inclusively;
    ``choices`` lists the allowed values of an ``enum`` field.
    """

    type: str
    required: bool = False
    choices: tuple[Any, ...] = field(default_factory=tuple)
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in FIELD_TYPES:
            raise ValueError(f"unknown field type: {self.type!r}")
        if self.type == "enum" and not self.choices:
            raise ValueError("enum fields need at least one choice")
        if (self.minimum is not None or self.maximum is not None) and self.type not in (
            "int",
            "float",
        ):
            raise ValueError("ranges apply only to int and float fields")


@dataclass(frozen=True)
class SchemaIssue:
    """One schema violation at a dotted key path."""

    path: str
    message: str


def resolve_chain(layers: Mapping[str, Layer], target: str) -> tuple[str, ...]:
    """Return the layer names from the root ancestor down to ``target``.

    Raises :class:`InheritanceCycleError` on a loop and :class:`KeyError` when
    ``target`` or a parent it extends is not defined.
    """
    visited: list[str] = []
    current: str | None = target
    while current is not None:
        if current in visited:
            raise InheritanceCycleError(visited[visited.index(current) :] + [current])
        if current not in layers:
            raise KeyError(f"undefined configuration layer: {current!r}")
        visited.append(current)
        current = layers[current].extends
    return tuple(reversed(visited))


def merge_layers(layers: Sequence[Layer]) -> ResolvedConfig:
    """Deep-merge ``layers`` in order, later layers overriding earlier ones."""
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer in layers:
        _merge_into(values, layer.values, layer.name, "", provenance)
    return ResolvedConfig(
        chain=tuple(layer.name for layer in layers),
        values=values,
        provenance=dict(sorted(provenance.items())),
    )


def resolve(
    layers: Mapping[str, Layer],
    target: str,
    variables: Mapping[str, str] | None = None,
) -> ResolvedConfig:
    """Resolve ``target`` through its inheritance chain and interpolate it."""
    chain = resolve_chain(layers, target)
    merged = merge_layers([layers[name] for name in chain])
    return ResolvedConfig(
        chain=merged.chain,
        values=interpolate(merged.values, variables or {}),
        provenance=merged.provenance,
    )


def interpolate(values: Mapping[str, Any], variables: Mapping[str, str]) -> dict[str, Any]:
    """Return a copy of ``values`` with every ``${VAR}`` reference substituted.

    Raises :class:`UnresolvedVariableError` naming every unknown or malformed
    reference instead of leaving any of them in place.
    """
    problems: list[tuple[str, str]] = []
    result = _interpolate_value(values, variables, "", problems)
    if problems:
        raise UnresolvedVariableError(problems)
    return result


def iter_leaves(values: Mapping[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    """Return ``(dotted_path, value)`` pairs for every leaf, sorted by path."""
    leaves: list[tuple[str, Any]] = []
    for key, value in values.items():
        path = _join(prefix, key)
        if isinstance(value, Mapping):
            leaves.extend(iter_leaves(value, path))
        else:
            leaves.append((path, value))
    return sorted(leaves, key=lambda leaf: leaf[0])


def get_path(values: Mapping[str, Any], path: str, default: Any = None) -> Any:
    """Return the value at dotted ``path`` or ``default`` when it is absent."""
    current: Any = values
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return default
        current = current[part]
    return current


def validate(values: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> list[SchemaIssue]:
    """Check ``values`` against ``schema`` and return issues sorted by path."""
    issues: list[SchemaIssue] = []
    for path, spec in sorted(schema.items()):
        value = get_path(values, path, _MISSING)
        if value is _MISSING:
            if spec.required:
                issues.append(SchemaIssue(path, "required key is missing"))
            continue
        message = _check_field(value, spec)
        if message is not None:
            issues.append(SchemaIssue(path, message))
    return issues


def _check_field(value: Any, spec: FieldSpec) -> str | None:
    if spec.type == "enum":
        if value not in spec.choices:
            return f"expected one of {list(spec.choices)!r}, got {value!r}"
        return None
    if spec.type == "bool":
        ok = isinstance(value, bool)
    elif spec.type == "int":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif spec.type == "float":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    else:
        ok = isinstance(value, str)
    if not ok:
        return f"expected {spec.type}, got {type(value).__name__}"
    if spec.minimum is not None and value < spec.minimum:
        return f"value {value!r} is below minimum {spec.minimum!r}"
    if spec.maximum is not None and value > spec.maximum:
        return f"value {value!r} is above maximum {spec.maximum!r}"
    return None


def _merge_into(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    prefix: str,
    provenance: dict[str, str],
) -> None:
    for key, value in source.items():
        path = _join(prefix, key)
        existing = target.get(key)
        if isinstance(value, Mapping):
            if not isinstance(existing, dict):
                _forget(provenance, path)
                existing = target[key] = {}
            _merge_into(existing, value, layer, path, provenance)
        else:
            _forget(provenance, path)
            target[key] = _copy(value)
            provenance[path] = layer


def _forget(provenance: dict[str, str], path: str) -> None:
    """Drop provenance for ``path`` and everything nested below it."""
    for recorded in [p for p in provenance if p == path or p.startswith(path + ".")]:
        del provenance[recorded]


def _interpolate_value(
    value: Any,
    variables: Mapping[str, str],
    path: str,
    problems: list[tuple[str, str]],
) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _interpolate_value(item, variables, _join(path, key), problems)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _interpolate_value(item, variables, f"{path}[{index}]", problems)
            for index, item in enumerate(value)
        ]
    if not isinstance(value, str):
        return value

    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if _VARIABLE_NAME.fullmatch(name) and name in variables:
            return str(variables[name])
        problems.append((path, match.group(0)))
        return ""

    substituted = _REFERENCE.sub(substitute, value)
    if "${" in _REFERENCE.sub("", value):
        problems.append((path, "${"))
    return substituted


def _join(prefix: str, key: Any) -> str:
    if not isinstance(key, str) or not key or "." in key:
        raise ValueError(f"configuration keys must be non-empty strings without dots: {key!r}")
    return f"{prefix}.{key}" if prefix else key


def _copy(value: Any) -> Any:
    if isinstance(value, list):
        return [_copy(item) for item in value]
    return value
