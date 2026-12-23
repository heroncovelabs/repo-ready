"""Resolve layered configuration (base -> environment -> override).

Pure standard library.  A configuration is described by named :class:`Layer`
objects.  Each layer has a role (``base``, ``environment`` or ``override``) and
may ``extend`` one parent layer, for example::

    Layer("base", "base", {"db": {"host": "localhost", "port": 5432}})
    Layer("production", "environment", {"db": {"host": "db.internal"}}, extends="base")
    Layer("hotfix", "override", {"db": {"port": 6432}}, extends="production")

:func:`resolve` walks the ``extends`` chain from the requested layer up to its
root, raising :class:`InheritanceCycleError` when a layer is reached twice and
:class:`ConfigResolutionError` when roles run backwards (an environment cannot
extend an override).  The chain is then deep-merged root first: mappings merge
key by key, every other value (lists included) replaces what was there.  The
result records, for every dotted leaf path, the layer that last set it.

String values are interpolated against a variables mapping: ``${VAR}`` is
replaced by the variable's value, and a string that is exactly one reference
takes the variable's value as is, keeping its type.  Resolution fails closed:
any unknown variable or malformed reference raises
:class:`UnresolvedVariableError` listing every offending path.

:func:`validate_schema` checks resolved values against typed
:class:`FieldSpec` entries (``str``, ``int``, ``float``, ``bool``, ``enum``,
with optional ``minimum``/``maximum`` ranges and ``required`` flags).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "FIELD_TYPES",
    "ROLES",
    "ConfigResolutionError",
    "FieldSpec",
    "InheritanceCycleError",
    "Layer",
    "ResolvedConfig",
    "SchemaViolation",
    "UnresolvedReference",
    "UnresolvedVariableError",
    "flatten",
    "resolve",
    "validate_schema",
]

#: Layer roles in the order they may be stacked.
ROLES: tuple[str, ...] = ("base", "environment", "override")

#: Value types a :class:`FieldSpec` may declare.
FIELD_TYPES: tuple[str, ...] = ("str", "int", "float", "bool", "enum")

_REFERENCE = re.compile(r"\$\{([^}]*)\}")
_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ConfigResolutionError(ValueError):
    """Raised when layers cannot be combined into one configuration."""


class InheritanceCycleError(ConfigResolutionError):
    """Raised when the ``extends`` chain loops back on itself."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("inheritance cycle: " + " -> ".join(cycle))


@dataclass(frozen=True)
class UnresolvedReference:
    """One ``${...}`` reference that could not be interpolated."""

    path: str
    layer: str
    reference: str


class UnresolvedVariableError(ConfigResolutionError):
    """Raised when interpolation meets unknown variables or malformed references."""

    def __init__(self, unresolved: tuple[UnresolvedReference, ...]) -> None:
        self.unresolved = unresolved
        details = ", ".join(f"{u.path} ({u.layer}): {u.reference}" for u in unresolved)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class Layer:
    """A named set of configuration values stacked on an optional parent."""

    name: str
    role: str
    values: Mapping[str, Any]
    extends: str | None = None

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"layer {self.name!r}: unknown role {self.role!r}")


@dataclass(frozen=True)
class ResolvedConfig:
    """Merged configuration with per-leaf provenance.

    ``raw_values`` is the merge before interpolation, ``values`` after it.
    ``provenance`` maps each dotted leaf path to the layer that set it.
    """

    chain: tuple[Layer, ...]
    raw_values: dict[str, Any]
    values: dict[str, Any]
    provenance: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class FieldSpec:
    """Expected type and constraints for one dotted configuration path."""

    type: str
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in FIELD_TYPES:
            raise ValueError(f"unknown field type {self.type!r}")
        if self.type == "enum" and not self.choices:
            raise ValueError("enum fields need choices")
        has_range = self.minimum is not None or self.maximum is not None
        if has_range and self.type not in ("int", "float"):
            raise ValueError("ranges apply to int and float fields only")


@dataclass(frozen=True)
class SchemaViolation:
    """A resolved value that does not satisfy its :class:`FieldSpec`."""

    path: str
    layer: str | None
    code: str
    message: str


def flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Map every dotted leaf path in ``values`` to its value."""
    leaves: dict[str, Any] = {}
    for key, value in values.items():
        if not isinstance(key, str) or not key or "." in key:
            raise ConfigResolutionError(f"invalid key {key!r} under {prefix or '<root>'}")
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping):
            leaves.update(flatten(value, path))
        else:
            leaves[path] = value
    return leaves


def _build_chain(layers: Mapping[str, Layer], target: str) -> tuple[Layer, ...]:
    """Return the layers from the root down to ``target``."""
    chain: list[Layer] = []
    seen: list[str] = []
    name: str | None = target
    while name is not None:
        if name in seen:
            raise InheritanceCycleError(tuple(seen[seen.index(name):]) + (name,))
        if name not in layers:
            raise ConfigResolutionError(f"unknown layer {name!r}")
        seen.append(name)
        chain.append(layers[name])
        name = layers[name].extends
    chain.reverse()
    for parent, child in zip(chain, chain[1:]):
        if ROLES.index(child.role) < ROLES.index(parent.role):
            raise ConfigResolutionError(
                f"{child.role} layer {child.name!r} cannot extend {parent.role} layer {parent.name!r}"
            )
    return tuple(chain)


def _merge(
    target: dict[str, Any],
    values: Mapping[str, Any],
    layer: str,
    provenance: dict[str, str],
    prefix: str = "",
) -> None:
    """Deep-merge ``values`` into ``target``, recording ``layer`` per leaf."""
    for key, value in values.items():
        path = f"{prefix}.{key}" if prefix else key
        current = target.get(key)
        if isinstance(value, Mapping) and isinstance(current, dict):
            _merge(current, value, layer, provenance, path)
            continue
        for stale in [p for p in provenance if p == path or p.startswith(path + ".")]:
            del provenance[stale]
        if isinstance(value, Mapping):
            target[key] = {}
            _merge(target[key], value, layer, provenance, path)
        else:
            target[key] = value
            provenance[path] = layer


def _interpolate_string(
    text: str, variables: Mapping[str, Any], path: str, layer: str, errors: list[UnresolvedReference]
) -> Any:
    whole = _REFERENCE.fullmatch(text)
    if whole and whole.group(1) in variables and _VARIABLE_NAME.fullmatch(whole.group(1)):
        return variables[whole.group(1)]

    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if _VARIABLE_NAME.fullmatch(name) and name in variables:
            return str(variables[name])
        errors.append(UnresolvedReference(path, layer, match.group(0)))
        return match.group(0)

    result = _REFERENCE.sub(substitute, text)
    if "${" in _REFERENCE.sub("", text):
        errors.append(UnresolvedReference(path, layer, text))
    return result


def _interpolate(
    values: Mapping[str, Any],
    variables: Mapping[str, Any],
    provenance: Mapping[str, str],
    errors: list[UnresolvedReference],
    prefix: str = "",
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in values.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            result[key] = _interpolate(value, variables, provenance, errors, path)
        elif isinstance(value, str):
            result[key] = _interpolate_string(value, variables, path, provenance[path], errors)
        else:
            result[key] = value
    return result


def resolve(
    layers: Iterable[Layer], target: str, variables: Mapping[str, Any] | None = None
) -> ResolvedConfig:
    """Merge the ``extends`` chain ending at ``target`` and interpolate it.

    Raises :class:`InheritanceCycleError` for cyclic chains,
    :class:`UnresolvedVariableError` for unresolvable ``${...}`` references and
    :class:`ConfigResolutionError` for unknown layers, duplicate layer names,
    invalid keys or out-of-order roles.
    """
    by_name: dict[str, Layer] = {}
    for layer in layers:
        if layer.name in by_name:
            raise ConfigResolutionError(f"duplicate layer {layer.name!r}")
        by_name[layer.name] = layer
    chain = _build_chain(by_name, target)

    raw: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer in chain:
        flatten(layer.values)  # rejects invalid keys before merging
        _merge(raw, layer.values, layer.name, provenance)

    errors: list[UnresolvedReference] = []
    values = _interpolate(raw, variables or {}, provenance, errors)
    if errors:
        unique = sorted(set(errors), key=lambda u: (u.path, u.reference))
        raise UnresolvedVariableError(tuple(unique))
    return ResolvedConfig(chain, raw, values, dict(sorted(provenance.items())))


def _type_error(value: Any, spec: FieldSpec) -> str | None:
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
    return None if ok else f"expected {spec.type}, got {type(value).__name__}"


def validate_schema(resolved: ResolvedConfig, schema: Mapping[str, FieldSpec]) -> list[SchemaViolation]:
    """Check resolved values against ``schema``; violations are sorted by path."""
    leaves = flatten(resolved.values)
    violations: list[SchemaViolation] = []
    for path, spec in schema.items():
        if path not in leaves:
            if spec.required:
                violations.append(SchemaViolation(path, None, "required", "required key is missing"))
            continue
        value = leaves[path]
        layer = resolved.provenance.get(path)
        problem = _type_error(value, spec)
        if problem:
            code = "enum" if spec.type == "enum" else "type"
            violations.append(SchemaViolation(path, layer, code, problem))
            continue
        if spec.minimum is not None and value < spec.minimum:
            violations.append(SchemaViolation(path, layer, "range", f"{value!r} is below minimum {spec.minimum!r}"))
        elif spec.maximum is not None and value > spec.maximum:
            violations.append(SchemaViolation(path, layer, "range", f"{value!r} is above maximum {spec.maximum!r}"))
    return sorted(violations, key=lambda v: (v.path, v.code))
