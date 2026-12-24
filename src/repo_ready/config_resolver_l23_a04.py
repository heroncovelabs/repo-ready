"""Resolve layered multi-environment configuration with provenance.

A configuration is described by named :class:`Layer` objects.  Each layer may
``extend`` one parent layer, so a typical setup is ``base`` -> ``prod`` ->
``prod-override``.  :func:`resolve` follows the ``extends`` links from the
target layer back to its root, rejects cycles with
:class:`InheritanceCycleError`, and deep-merges the layers from root to
target:

- two mappings merge key by key, recursively;
- any other value (scalars, lists, ``None``) replaces what was there.

Every leaf of the merged configuration is attributed to the layer that set it
last; leaves are addressed by dotted key paths such as ``"db.pool.size"``, so
keys must be non-empty strings without dots.

After merging, ``${VAR}`` references inside string values are interpolated
from an explicit ``variables`` mapping.  Interpolation fails closed: any
unknown, malformed or unterminated reference raises
:class:`UnresolvedVariableError` listing every offending path.  A string that
is exactly one reference takes the variable's value unchanged, so typed
variables keep their type.

:func:`validate` checks a resolved configuration against a schema of
:class:`FieldSpec` entries (``str``, ``int``, ``float``, ``bool`` or ``enum``
types, optional ``minimum``/``maximum`` range and ``required`` flag) and
returns sorted :class:`SchemaViolation` records.

Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ConfigError",
    "FieldSpec",
    "InheritanceCycleError",
    "Layer",
    "Resolution",
    "SchemaViolation",
    "UnresolvedVariableError",
    "flatten",
    "inheritance_chain",
    "interpolate",
    "resolve",
    "validate",
]

FIELD_TYPES = ("str", "int", "float", "bool", "enum")

_REFERENCE = re.compile(r"\$\{([^{}]*)\}")
_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_MISSING = object()


class ConfigError(ValueError):
    """Raised for invalid layers, keys or schema definitions."""


class InheritanceCycleError(ConfigError):
    """Raised when ``extends`` links form a cycle.

    ``cycle`` lists the layer names along the cycle, starting and ending with
    the same layer.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("inheritance cycle: " + " -> ".join(cycle))


class UnresolvedVariableError(ConfigError):
    """Raised when interpolation cannot resolve every ``${VAR}`` reference.

    ``unresolved`` holds sorted ``(dotted_path, reference)`` pairs, where
    ``reference`` is the offending text such as ``"${DB_HOST}"``.
    """

    def __init__(self, unresolved: Iterable[tuple[str, str]]) -> None:
        self.unresolved = tuple(sorted(set(unresolved)))
        details = ", ".join(f"{path}: {ref}" for path, ref in self.unresolved)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class Layer:
    """One named configuration layer, optionally extending a parent layer."""

    name: str
    values: Mapping[str, Any]
    extends: str | None = None


@dataclass(frozen=True)
class Resolution:
    """Result of :func:`resolve`.

    ``chain`` lists the layers applied, root first.  ``raw`` is the merged
    configuration before interpolation and ``config`` after it.
    ``provenance`` maps each dotted leaf path to the layer that set it, and
    ``layer_paths`` maps each layer in the chain to the leaf paths it defines.
    """

    chain: tuple[str, ...]
    raw: dict[str, Any]
    config: dict[str, Any]
    provenance: dict[str, str]
    layer_paths: dict[str, frozenset[str]]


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
            raise ConfigError(f"unknown field type {self.type!r}")
        if self.type == "enum" and not self.choices:
            raise ConfigError("enum fields need at least one choice")
        if self.type != "enum" and self.choices:
            raise ConfigError("choices are only valid for enum fields")
        has_range = self.minimum is not None or self.maximum is not None
        if has_range and self.type not in ("int", "float"):
            raise ConfigError("ranges are only valid for int and float fields")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ConfigError("minimum must not exceed maximum")


@dataclass(frozen=True)
class SchemaViolation:
    """One schema failure; ``kind`` is ``"required"``, ``"type"``, ``"enum"`` or ``"range"``."""

    path: str
    kind: str
    message: str


def inheritance_chain(layers: Mapping[str, Layer], target: str) -> tuple[str, ...]:
    """Return the layer names from the root down to ``target``."""
    chain: list[str] = []
    name: str | None = target
    while name is not None:
        if name in chain:
            start = chain.index(name)
            raise InheritanceCycleError((*chain[start:], name))
        if name not in layers:
            raise ConfigError(f"unknown layer {name!r}")
        chain.append(name)
        name = layers[name].extends
    return tuple(reversed(chain))


def flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Map every leaf of a nested mapping to its dotted key path."""
    leaves: dict[str, Any] = {}
    for key, value in values.items():
        path = _join(prefix, key)
        if isinstance(value, Mapping):
            leaves.update(flatten(value, path))
        else:
            leaves[path] = value
    return leaves


def resolve(
    layers: Iterable[Layer],
    target: str,
    variables: Mapping[str, Any] | None = None,
) -> Resolution:
    """Merge the inheritance chain of ``target`` and interpolate variables."""
    by_name: dict[str, Layer] = {}
    for layer in layers:
        if layer.name in by_name:
            raise ConfigError(f"duplicate layer {layer.name!r}")
        by_name[layer.name] = layer
    chain = inheritance_chain(by_name, target)

    raw: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    layer_paths: dict[str, frozenset[str]] = {}
    for name in chain:
        values = by_name[name].values
        _check_keys(values, name, "")
        _merge(raw, values, name, "", provenance)
        layer_paths[name] = frozenset(flatten(values))

    return Resolution(
        chain=chain,
        raw=raw,
        config=interpolate(raw, variables or {}),
        provenance=dict(sorted(provenance.items())),
        layer_paths=layer_paths,
    )


def interpolate(values: Mapping[str, Any], variables: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``values`` with ``${VAR}`` references substituted.

    Raises :class:`UnresolvedVariableError` if any reference cannot be resolved.
    """
    unresolved: list[tuple[str, str]] = []
    result = _interpolate_value(dict(values), "", variables, unresolved)
    if unresolved:
        raise UnresolvedVariableError(unresolved)
    return result


def validate(config: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> tuple[SchemaViolation, ...]:
    """Check ``config`` against ``schema`` and return violations sorted by path."""
    violations: list[SchemaViolation] = []
    for path, spec in schema.items():
        value = _lookup(config, path)
        if value is _MISSING:
            if spec.required:
                violations.append(SchemaViolation(path, "required", "required key is missing"))
            continue
        violation = _check_field(path, value, spec)
        if violation is not None:
            violations.append(violation)
    return tuple(sorted(violations, key=lambda v: (v.path, v.kind, v.message)))


def _join(prefix: str, key: str) -> str:
    return f"{prefix}.{key}" if prefix else key


def _check_keys(values: Mapping[str, Any], layer: str, prefix: str) -> None:
    for key, value in values.items():
        if not isinstance(key, str) or not key or "." in key:
            location = f" under {prefix!r}" if prefix else ""
            raise ConfigError(f"layer {layer!r}: invalid key {key!r}{location}")
        if isinstance(value, Mapping):
            _check_keys(value, layer, _join(prefix, key))


def _merge(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    prefix: str,
    provenance: dict[str, str],
) -> None:
    for key, value in source.items():
        path = _join(prefix, key)
        current = target.get(key)
        if isinstance(value, Mapping):
            if not isinstance(current, dict):
                provenance.pop(path, None)
                current = target[key] = {}
            _merge(current, value, layer, path, provenance)
        else:
            if isinstance(current, dict):
                for stale in [p for p in provenance if p.startswith(path + ".")]:
                    del provenance[stale]
            target[key] = value
            provenance[path] = layer


def _interpolate_value(
    value: Any,
    path: str,
    variables: Mapping[str, Any],
    unresolved: list[tuple[str, str]],
) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _interpolate_value(item, _join(path, key), variables, unresolved)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _interpolate_value(item, f"{path}[{index}]", variables, unresolved)
            for index, item in enumerate(value)
        ]
    if isinstance(value, str):
        return _interpolate_str(value, path, variables, unresolved)
    return value


def _interpolate_str(
    value: str,
    path: str,
    variables: Mapping[str, Any],
    unresolved: list[tuple[str, str]],
) -> Any:
    def known(name: str) -> bool:
        return _VARIABLE_NAME.match(name) is not None and name in variables

    whole = _REFERENCE.fullmatch(value)
    if whole is not None and known(whole.group(1)):
        return variables[whole.group(1)]

    def substitute(match: re.Match[str]) -> str:
        if known(match.group(1)):
            return str(variables[match.group(1)])
        unresolved.append((path, match.group(0)))
        return match.group(0)

    result = _REFERENCE.sub(substitute, value)
    leftover = _REFERENCE.sub("", value)
    start = leftover.find("${")
    if start >= 0:
        unresolved.append((path, leftover[start:]))
    return result


def _lookup(config: Mapping[str, Any], path: str) -> Any:
    node: Any = config
    for key in path.split("."):
        if not isinstance(node, Mapping) or key not in node:
            return _MISSING
        node = node[key]
    return node


def _check_field(path: str, value: Any, spec: FieldSpec) -> SchemaViolation | None:
    if spec.type == "enum":
        if value not in spec.choices:
            return SchemaViolation(path, "enum", f"{value!r} is not one of {list(spec.choices)!r}")
        return None

    is_bool = isinstance(value, bool)
    type_ok = {
        "str": isinstance(value, str),
        "int": isinstance(value, int) and not is_bool,
        "float": isinstance(value, (int, float)) and not is_bool,
        "bool": is_bool,
    }[spec.type]
    if not type_ok:
        return SchemaViolation(path, "type", f"expected {spec.type}, got {type(value).__name__}")
    if spec.minimum is not None and value < spec.minimum:
        return SchemaViolation(path, "range", f"{value!r} is below minimum {spec.minimum!r}")
    if spec.maximum is not None and value > spec.maximum:
        return SchemaViolation(path, "range", f"{value!r} is above maximum {spec.maximum!r}")
    return None
