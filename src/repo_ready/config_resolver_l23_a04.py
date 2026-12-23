"""Multi-environment configuration inheritance resolver.

``resolve_config(layers, environment, ...)`` builds one effective configuration:

- ``layers`` maps a layer name to a :class:`Layer`.  Each layer optionally
  ``extends`` a parent layer (typically ``base`` -> ``staging`` -> ``production``).
  The chain from the root ancestor down to ``environment`` is merged in that order
  with a recursive deep merge: nested mappings merge key by key, every other value
  (including lists) replaces the inherited one.
- ``overrides`` is an optional final layer applied on top of the environment.
- Inheritance cycles, unknown parent layers and self-extension raise
  :class:`CyclicInheritanceError` or :class:`ConfigError`.
- Provenance is tracked per leaf: ``ResolvedConfig.provenance`` maps each dotted
  key path (``"db.host"``) to the name of the layer that last set it.
- ``${NAME}`` references in string values are replaced from ``variables``.  A
  reference without a matching variable raises :class:`UnresolvedVariableError`
  (fail-closed); a string that is exactly one reference takes the variable's value
  unchanged, so typed values keep their type.
- An optional ``schema`` maps dotted key paths to :class:`FieldSpec` entries
  (``str``, ``int``, ``float``, ``bool``, ``enum`` with ``choices``, numeric
  ``minimum``/``maximum`` ranges, ``required``).  Violations raise
  :class:`ConfigValidationError` listing every issue sorted by path.

Leaves are non-mapping values.  Dotted key paths therefore cannot contain ``.``.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "OVERRIDE_LAYER",
    "ConfigError",
    "ConfigValidationError",
    "CyclicInheritanceError",
    "FieldSpec",
    "Layer",
    "ResolvedConfig",
    "SchemaIssue",
    "UnresolvedVariableError",
    "flatten",
    "inheritance_chain",
    "resolve_config",
    "validate_values",
]

OVERRIDE_LAYER = "override"
_TYPES = frozenset({"str", "int", "float", "bool", "enum"})
_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigError(ValueError):
    """Malformed layers, keys, schema or variables."""


class CyclicInheritanceError(ConfigError):
    """A layer eventually extends itself; ``cycle`` lists the loop."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("inheritance cycle: " + " -> ".join(cycle))


class UnresolvedVariableError(ConfigError):
    """A ``${NAME}`` reference has no variable value."""

    def __init__(self, path: str, names: tuple[str, ...]) -> None:
        self.path = path
        self.names = names
        super().__init__(f"unresolved variable(s) {', '.join(names)} at {path!r}")


@dataclass(frozen=True)
class Layer:
    """One configuration layer; ``extends`` names its parent layer or is ``None``."""

    name: str
    values: Mapping[str, Any]
    extends: str | None = None


@dataclass(frozen=True)
class FieldSpec:
    """Type and constraints for one dotted key path."""

    type: str
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in _TYPES:
            raise ConfigError(f"unknown field type {self.type!r}")
        object.__setattr__(self, "choices", tuple(self.choices))
        if self.type == "enum" and not self.choices:
            raise ConfigError("enum field needs at least one choice")
        if self.type != "enum" and self.choices:
            raise ConfigError("choices are only valid for enum fields")
        numeric = self.type in ("int", "float")
        if (self.minimum is not None or self.maximum is not None) and not numeric:
            raise ConfigError("minimum/maximum are only valid for int or float fields")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ConfigError("minimum is greater than maximum")


@dataclass(frozen=True)
class SchemaIssue:
    """One schema violation at a dotted key path."""

    path: str
    message: str


@dataclass(frozen=True)
class ResolvedConfig:
    """Effective configuration for one environment.

    ``provenance`` maps every leaf path to the layer that set it.
    ``unmatched_overrides`` lists override leaf paths that no inherited layer defined.
    """

    environment: str
    values: dict[str, Any]
    provenance: dict[str, str]
    unmatched_overrides: tuple[str, ...] = ()


def flatten(values: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``{dotted.path: leaf}`` for every non-mapping leaf of ``values``."""
    out: dict[str, Any] = {}

    def walk(node: Mapping[str, Any], prefix: str) -> None:
        for key, value in node.items():
            path = prefix + key
            if isinstance(value, Mapping):
                walk(value, path + ".")
            else:
                out[path] = value

    walk(values, "")
    return out


def inheritance_chain(layers: Mapping[str, Layer], environment: str) -> tuple[str, ...]:
    """Return layer names from the root ancestor down to ``environment``.

    Raises :class:`CyclicInheritanceError` on a loop and :class:`ConfigError`
    when a layer or parent is unknown.
    """
    chain: list[str] = []
    name: str | None = environment
    while name is not None:
        if name not in layers:
            raise ConfigError(f"unknown layer {name!r}")
        if name in chain:
            raise CyclicInheritanceError(tuple(chain[chain.index(name) :] + [name]))
        chain.append(name)
        name = layers[name].extends
    return tuple(reversed(chain))


def _check_key(key: Any, prefix: str) -> None:
    if not isinstance(key, str) or not key or "." in key:
        raise ConfigError(f"invalid key {prefix + str(key)!r}: keys must be non-empty strings without '.'")


def _merge(target: dict[str, Any], provenance: dict[str, str], source: Mapping[str, Any], layer: str, prefix: str) -> None:
    for key, value in source.items():
        _check_key(key, prefix)
        path = prefix + key
        if isinstance(value, Mapping):
            if not isinstance(target.get(key), dict):
                provenance.pop(path, None)
                target[key] = {}
            _merge(target[key], provenance, value, layer, path + ".")
        else:
            if isinstance(target.get(key), dict):
                for stale in [p for p in provenance if p.startswith(path + ".")]:
                    del provenance[stale]
            target[key] = copy.deepcopy(value)
            provenance[path] = layer


def _interpolate(value: Any, variables: Mapping[str, Any], path: str) -> Any:
    if isinstance(value, dict):
        return {k: _interpolate(v, variables, f"{path}.{k}" if path else k) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(item, variables, f"{path}[{i}]") for i, item in enumerate(value)]
    if not isinstance(value, str):
        return value
    full = _REF.fullmatch(value)
    if full and full.group(1) in variables:
        return copy.deepcopy(variables[full.group(1)])
    missing = tuple(sorted({name for name in _REF.findall(value) if name not in variables}))
    if missing:
        raise UnresolvedVariableError(path, missing)
    return _REF.sub(lambda match: str(variables[match.group(1)]), value)


def _check_value(value: Any, spec: FieldSpec) -> str | None:
    if spec.type == "str":
        ok = isinstance(value, str)
    elif spec.type == "int":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif spec.type == "float":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    elif spec.type == "bool":
        ok = isinstance(value, bool)
    else:
        ok = any(type(value) is type(choice) and value == choice for choice in spec.choices)
        if not ok:
            return f"must be one of {list(spec.choices)!r}, got {value!r}"
        return None
    if not ok:
        return f"expected {spec.type}, got {type(value).__name__}"
    if spec.minimum is not None and value < spec.minimum:
        return f"must be >= {spec.minimum}, got {value!r}"
    if spec.maximum is not None and value > spec.maximum:
        return f"must be <= {spec.maximum}, got {value!r}"
    return None


def validate_values(values: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> tuple[SchemaIssue, ...]:
    """Return every schema violation in ``values``, sorted by dotted path."""
    flat = flatten(values)
    issues: list[SchemaIssue] = []
    for path in sorted(schema):
        spec = schema[path]
        if not isinstance(spec, FieldSpec):
            raise ConfigError(f"schema entry {path!r} must be a FieldSpec")
        if path not in flat:
            if spec.required:
                issues.append(SchemaIssue(path, "required key is missing"))
            continue
        message = _check_value(flat[path], spec)
        if message is not None:
            issues.append(SchemaIssue(path, message))
    return tuple(issues)


def resolve_config(
    layers: Mapping[str, Layer],
    environment: str,
    overrides: Mapping[str, Any] | None = None,
    variables: Mapping[str, Any] | None = None,
    schema: Mapping[str, FieldSpec] | None = None,
) -> ResolvedConfig:
    """Resolve ``environment`` from ``layers`` with optional overrides, variables and schema.

    Raises :class:`ConfigError` for malformed input, :class:`CyclicInheritanceError`
    for loops, :class:`UnresolvedVariableError` for missing variables and
    :class:`ConfigValidationError` when ``schema`` is given and violated.
    """
    if not isinstance(layers, Mapping):
        raise ConfigError("layers must be a mapping of name to Layer")
    if not isinstance(environment, str) or not environment:
        raise ConfigError("environment must be a non-empty string")
    if OVERRIDE_LAYER in layers:
        raise ConfigError(f"layer name {OVERRIDE_LAYER!r} is reserved for overrides")
    for name, layer in layers.items():
        if not isinstance(layer, Layer):
            raise ConfigError(f"layer {name!r} must be a Layer")
        if layer.extends is not None and (not isinstance(layer.extends, str) or not layer.extends):
            raise ConfigError(f"layer {name!r} has an invalid extends value")

    merged: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for name in inheritance_chain(layers, environment):
        _merge(merged, provenance, layers[name].values, name, "")

    unmatched: tuple[str, ...] = ()
    if overrides is not None:
        if not isinstance(overrides, Mapping):
            raise ConfigError("overrides must be a mapping")
        existing = set(flatten(merged))
        _merge(merged, provenance, overrides, OVERRIDE_LAYER, "")
        unmatched = tuple(sorted(path for path in flatten(overrides) if path not in existing))

    if variables is None:
        variables = {}
    if not isinstance(variables, Mapping):
        raise ConfigError("variables must be a mapping")
    values = _interpolate(merged, variables, "")

    if schema is not None:
        issues = validate_values(values, schema)
        if issues:
            raise ConfigValidationError(issues)

    return ResolvedConfig(
        environment=environment,
        values=values,
        provenance=dict(sorted(provenance.items())),
        unmatched_overrides=unmatched,
    )


class ConfigValidationError(ConfigError):
    """Schema violations found while resolving; ``issues`` is sorted by path."""

    def __init__(self, issues: tuple[SchemaIssue, ...]) -> None:
        self.issues = tuple(issues)
        super().__init__("; ".join(f"{i.path}: {i.message}" for i in self.issues))
