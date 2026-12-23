"""Multi-environment configuration inheritance resolver.

A configuration is assembled from named :class:`Layer` objects.  Each layer
holds a nested mapping of values and may ``extends`` other layers.  Resolving a
target layer walks its ``extends`` graph depth-first (parents before children,
in the order they are listed), deep-merges the layers in that order (later
layers win; nested mappings merge key by key, every other value, lists
included, is replaced as a whole) and finally applies an optional ``overrides``
mapping as the last layer named :data:`OVERRIDE_LAYER`.

Provenance: every leaf of the result is mapped to the name of the layer that
last set it, keyed by its exact dotted path (``"db.pool.size"``).

Cycles in the ``extends`` graph, unknown layer names and duplicate layer names
raise :class:`ConfigError` subclasses.  ``${NAME}`` references in string values
are replaced from a ``variables`` mapping; a reference without a value raises
:class:`UnresolvedVariableError` (fail closed).

:func:`validate_config` checks resolved values against a schema of
:class:`FieldSpec` entries (``str``, ``int``, ``float``, ``bool``, ``enum``,
with inclusive ``minimum``/``maximum`` ranges and ``required`` keys).
:func:`require_valid` raises :class:`ConfigValidationError` when any issue is
found.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

OVERRIDE_LAYER = "override"
SCHEMA_TYPES = frozenset({"str", "int", "float", "bool", "enum"})

_VAR_RE = re.compile(r"\$\{([^{}]*)\}")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class ConfigError(ValueError):
    """Base class for configuration resolution errors."""


class ConfigCycleError(ConfigError):
    """Raised when the ``extends`` graph contains a cycle."""


class UnknownLayerError(ConfigError):
    """Raised when a referenced layer does not exist."""


class InterpolationError(ConfigError):
    """Raised for malformed ``${...}`` references."""


class UnresolvedVariableError(InterpolationError):
    """Raised when a ``${NAME}`` reference has no value (fail closed)."""


class ConfigValidationError(ConfigError):
    """Raised by :func:`require_valid` when the schema check finds issues."""

    def __init__(self, issues: tuple[ValidationIssue, ...]) -> None:
        self.issues = issues
        summary = "; ".join(f"{i.path}: {i.message}" for i in issues)
        super().__init__(f"configuration is invalid: {summary}")


@dataclass(frozen=True)
class Layer:
    """A named configuration layer that may extend other layers by name."""

    name: str
    values: Mapping[str, Any] = field(default_factory=dict)
    extends: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ConfigError("layer name must be a non-empty string")
        if not isinstance(self.values, Mapping):
            raise ConfigError(f"layer {self.name!r} values must be a mapping")
        if not isinstance(self.extends, tuple) or not all(
            isinstance(parent, str) and parent for parent in self.extends
        ):
            raise ConfigError(f"layer {self.name!r} extends must be a tuple of layer names")


@dataclass(frozen=True)
class FieldSpec:
    """Schema entry for one dotted key path."""

    type: str
    required: bool = False
    choices: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in SCHEMA_TYPES:
            raise ConfigError(f"unknown schema type {self.type!r}")
        if self.type == "enum":
            if not self.choices or not all(isinstance(c, str) and c for c in self.choices):
                raise ConfigError("enum fields need a non-empty tuple of string choices")
        elif self.choices:
            raise ConfigError("choices are only valid for enum fields")
        has_range = self.minimum is not None or self.maximum is not None
        if has_range and self.type not in ("int", "float"):
            raise ConfigError("minimum/maximum are only valid for int and float fields")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ConfigError("minimum must not exceed maximum")


@dataclass(frozen=True)
class ResolvedConfig:
    """Result of :func:`resolve`.

    ``values`` is the nested, interpolated configuration; ``provenance`` maps
    every leaf dotted path to the layer that set it.  ``inherited_paths`` are the
    leaves present before the override layer and ``override_paths`` the leaves
    set by the override layer (empty when there are no overrides).
    """

    target: str
    layers: tuple[str, ...]
    values: Mapping[str, Any]
    provenance: Mapping[str, str]
    inherited_paths: frozenset[str]
    override_paths: tuple[str, ...]
    raw_values: Mapping[str, Any] = field(default_factory=dict)

    def get(self, path: str) -> Any:
        """Return the value at dotted ``path``; raise ``KeyError`` if absent."""
        found, value = _lookup(self.values, path)
        if not found:
            raise KeyError(path)
        return value

    def layer_of(self, path: str) -> str | None:
        """Return the layer that set leaf ``path``, or ``None``."""
        return self.provenance.get(path)


@dataclass(frozen=True)
class ValidationIssue:
    """One schema problem: ``rule`` is ``required``, ``type``, ``choice`` or ``range``."""

    path: str
    rule: str
    message: str
    layer: str | None


def resolve(
    layers: Sequence[Layer],
    target: str,
    *,
    overrides: Mapping[str, Any] | None = None,
    variables: Mapping[str, str] | None = None,
) -> ResolvedConfig:
    """Resolve layer ``target`` with its ancestors, then ``overrides``.

    Raises :class:`ConfigCycleError`, :class:`UnknownLayerError`,
    :class:`ConfigError` (duplicate or reserved names, bad keys) or
    :class:`InterpolationError` / :class:`UnresolvedVariableError`.
    """
    by_name: dict[str, Layer] = {}
    for layer in layers:
        if not isinstance(layer, Layer):
            raise ConfigError("layers must be Layer instances")
        if layer.name == OVERRIDE_LAYER:
            raise ConfigError(f"layer name {OVERRIDE_LAYER!r} is reserved for overrides")
        if layer.name in by_name:
            raise ConfigError(f"duplicate layer name {layer.name!r}")
        by_name[layer.name] = layer
    if not isinstance(target, str) or not target:
        raise ConfigError("target layer name must be a non-empty string")
    if overrides is not None and not isinstance(overrides, Mapping):
        raise ConfigError("overrides must be a mapping")
    variable_map = dict(variables or {})
    for name, value in variable_map.items():
        if not isinstance(value, str):
            raise ConfigError(f"variable {name!r} must have a string value")

    order = _linearize(by_name, target)
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for name in order:
        _merge_into(values, provenance, by_name[name].values, name)
    inherited = frozenset(_flatten(values))

    override_paths: tuple[str, ...] = ()
    applied = tuple(order)
    if overrides:
        _merge_into(values, provenance, overrides, OVERRIDE_LAYER)
        override_paths = tuple(sorted(_flatten(overrides)))
        applied = applied + (OVERRIDE_LAYER,)

    interpolated = _interpolate_tree(values, variable_map, "")
    return ResolvedConfig(
        target=target,
        layers=applied,
        values=interpolated,
        provenance=dict(sorted(provenance.items())),
        inherited_paths=inherited,
        override_paths=override_paths,
        raw_values=copy.deepcopy(values),
    )


def interpolate(text: str, variables: Mapping[str, str]) -> str:
    """Replace every ``${NAME}`` in ``text``; fail closed on unknown or malformed refs."""
    return _interpolate_text(text, variables, "")


def validate_config(
    resolved: ResolvedConfig, schema: Mapping[str, FieldSpec]
) -> tuple[ValidationIssue, ...]:
    """Return schema issues for ``resolved``, sorted by path then rule."""
    issues: list[ValidationIssue] = []
    for path in sorted(schema):
        _check_path(path)
        spec = schema[path]
        if not isinstance(spec, FieldSpec):
            raise ConfigError(f"schema entry {path!r} must be a FieldSpec")
        found, value = _lookup(resolved.values, path)
        layer = resolved.layer_of(path)
        if not found:
            if spec.required:
                issues.append(ValidationIssue(path, "required", "required key is missing", None))
            continue
        problem = _check_value(spec, value)
        if problem is not None:
            rule, message = problem
            issues.append(ValidationIssue(path, rule, message, layer))
    return tuple(sorted(issues, key=lambda i: (i.path, i.rule)))


def require_valid(resolved: ResolvedConfig, schema: Mapping[str, FieldSpec]) -> ResolvedConfig:
    """Return ``resolved`` unchanged, or raise :class:`ConfigValidationError`."""
    issues = validate_config(resolved, schema)
    if issues:
        raise ConfigValidationError(issues)
    return resolved


def flatten_paths(values: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``{dotted_path: leaf}`` for a nested mapping (empty mappings are leaves)."""
    return _flatten(values)


def _linearize(by_name: Mapping[str, Layer], target: str) -> list[str]:
    order: list[str] = []
    done: set[str] = set()
    stack: list[str] = []

    def visit(name: str) -> None:
        if name in stack:
            cycle = stack[stack.index(name) :] + [name]
            raise ConfigCycleError("inheritance cycle: " + " -> ".join(cycle))
        if name in done:
            return
        if name not in by_name:
            raise UnknownLayerError(f"unknown layer {name!r}")
        stack.append(name)
        for parent in by_name[name].extends:
            visit(parent)
        stack.pop()
        done.add(name)
        order.append(name)

    visit(target)
    return order


def _check_key(key: Any, prefix: str) -> None:
    if not isinstance(key, str) or not key or "." in key:
        where = f" under {prefix!r}" if prefix else ""
        raise ConfigError(f"invalid configuration key {key!r}{where}")


def _forget(provenance: dict[str, str], path: str) -> None:
    """Drop provenance for ``path`` and everything below it."""
    prefix = path + "."
    for existing in [p for p in provenance if p == path or p.startswith(prefix)]:
        del provenance[existing]


def _merge_into(
    target: dict[str, Any],
    provenance: dict[str, str],
    source: Mapping[str, Any],
    layer: str,
    prefix: str = "",
) -> None:
    """Deep-merge ``source`` into ``target`` in place, recording provenance."""
    for key, value in source.items():
        _check_key(key, prefix)
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping) and value:
            if isinstance(target.get(key), dict):
                provenance.pop(path, None)
            else:
                _forget(provenance, path)
                target[key] = {}
            _merge_into(target[key], provenance, value, layer, path)
        else:
            _forget(provenance, path)
            target[key] = copy.deepcopy(dict(value) if isinstance(value, Mapping) else value)
            provenance[path] = layer


def _flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in values.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping) and value:
            out.update(_flatten(value, path))
        else:
            out[path] = value
    return out


def _lookup(values: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    node: Any = values
    for segment in path.split("."):
        if not isinstance(node, Mapping) or segment not in node:
            return False, None
        node = node[segment]
    return True, node


def _interpolate_tree(value: Any, variables: Mapping[str, str], path: str) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _interpolate_tree(item, variables, f"{path}.{key}" if path else key)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_interpolate_tree(item, variables, f"{path}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, str):
        return _interpolate_text(value, variables, path)
    return value


def _interpolate_text(text: str, variables: Mapping[str, str], path: str) -> str:
    where = f"{path}: " if path else ""
    matches = list(_VAR_RE.finditer(text))
    if text.count("${") != len(matches):
        raise InterpolationError(f"{where}malformed variable reference in {text!r}")

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if not _IDENT_RE.match(name):
            raise InterpolationError(f"{where}malformed variable name {name!r}")
        if name not in variables:
            raise UnresolvedVariableError(f"{where}unresolved variable {name!r}")
        return variables[name]

    return _VAR_RE.sub(replace, text)


def _check_path(path: str) -> None:
    if not isinstance(path, str) or not path or any(not seg for seg in path.split(".")):
        raise ConfigError(f"invalid schema path {path!r}")


def _type_name(value: Any) -> str:
    return type(value).__name__


def _check_value(spec: FieldSpec, value: Any) -> tuple[str, str] | None:
    kind = spec.type
    if kind == "str":
        if not isinstance(value, str):
            return "type", f"expected str, got {_type_name(value)}"
        return None
    if kind == "bool":
        if not isinstance(value, bool):
            return "type", f"expected bool, got {_type_name(value)}"
        return None
    if kind == "enum":
        if not isinstance(value, str):
            return "type", f"expected enum string, got {_type_name(value)}"
        if value not in spec.choices:
            return "choice", f"must be one of {', '.join(spec.choices)}; got {value!r}"
        return None
    numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "int" and not (isinstance(value, int) and not isinstance(value, bool)):
        return "type", f"expected int, got {_type_name(value)}"
    if kind == "float":
        if not numeric:
            return "type", f"expected float, got {_type_name(value)}"
        if not math.isfinite(value):
            return "type", "expected a finite float"
    if spec.minimum is not None and value < spec.minimum:
        return "range", f"{value} is below minimum {spec.minimum}"
    if spec.maximum is not None and value > spec.maximum:
        return "range", f"{value} is above maximum {spec.maximum}"
    return None
