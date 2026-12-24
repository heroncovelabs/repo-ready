"""Multi-environment configuration inheritance resolver.

``resolve_config(layers, parents, target, variables=...)`` builds one effective
configuration for ``target``:

- ``layers`` maps a layer name (``"base"``, ``"staging"``, ``"override"``, ...)
  to a nested mapping of settings;
- ``parents`` maps a layer name to the ordered list of layers it inherits from.
  Parents are applied first, depth-first in declaration order, then the layer
  itself, so the layer's own values win.  A layer reached twice is applied once,
  at its first position;
- inheritance cycles (including self-inheritance) raise
  :class:`InheritanceCycleError`, and unknown layer names raise
  :class:`UnknownLayerError`.

Merging is deep: nested mappings merge key by key, any other value (including a
list) replaces the previous one.  :class:`ResolvedConfig.provenance` records,
for every leaf dotted key, the layer that last set it.

``${VAR}`` references in string leaves are interpolated from ``variables`` after
merging.  Unknown variables and malformed references fail closed with
:class:`UnresolvedVariableError` or :class:`ConfigError`; values are never left
partially expanded.

``FieldSpec`` declares typed schema fields (``str``, ``int``, ``float``,
``bool``, ``enum``, ``range`` and the ``required`` flag).  :func:`check_schema`
reports issues without raising; :func:`validate_schema` raises
:class:`ConfigValidationError` when any issue exists.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "KINDS",
    "ConfigError",
    "ConfigValidationError",
    "FieldSpec",
    "InheritanceCycleError",
    "ResolvedConfig",
    "SchemaIssue",
    "UnknownLayerError",
    "UnresolvedVariableError",
    "check_schema",
    "flatten",
    "interpolate",
    "resolve_config",
    "validate_schema",
]

KINDS = frozenset({"str", "int", "float", "bool", "enum", "range"})

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_REF = re.compile(r"\$\{([^{}]*)\}")


class ConfigError(ValueError):
    """Base error for malformed configuration input."""


class InheritanceCycleError(ConfigError):
    """Raised when the ``parents`` graph contains a cycle."""


class UnknownLayerError(ConfigError):
    """Raised when a layer, or a parent of a layer, is not defined."""


class UnresolvedVariableError(ConfigError):
    """Raised when a ``${VAR}`` reference has no value."""


@dataclass(frozen=True)
class SchemaIssue:
    """One schema problem: ``code`` is ``missing``, ``type``, ``enum`` or ``range``."""

    key: str
    code: str
    message: str


class ConfigValidationError(ConfigError):
    """Raised by :func:`validate_schema`; ``issues`` holds every problem, sorted by key."""

    def __init__(self, issues: Sequence[SchemaIssue]) -> None:
        self.issues: tuple[SchemaIssue, ...] = tuple(issues)
        super().__init__("; ".join(f"{i.key}: {i.message}" for i in self.issues))


@dataclass(frozen=True)
class ResolvedConfig:
    """Effective configuration: nested ``values``, leaf ``provenance`` and the layer ``chain``."""

    values: dict[str, Any]
    provenance: dict[str, str]
    chain: tuple[str, ...]

    def get(self, key: str) -> Any:
        """Return the leaf stored under dotted ``key``; raise ``KeyError`` if absent."""
        node: Any = self.values
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                raise KeyError(key)
            node = node[part]
        return node


@dataclass(frozen=True)
class FieldSpec:
    """Typed schema field.

    ``kind`` is one of :data:`KINDS`.  ``enum`` fields need non-empty ``choices``;
    ``range`` fields are numeric and need ``minimum`` and/or ``maximum``
    (inclusive).  Bounds on other kinds are rejected.
    """

    kind: str
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ConfigError(f"unknown field kind: {self.kind!r}")
        if not isinstance(self.required, bool):
            raise ConfigError("required must be a bool")
        object.__setattr__(self, "choices", tuple(self.choices))
        if self.kind == "enum":
            if not self.choices:
                raise ConfigError("enum field needs at least one choice")
        elif self.choices:
            raise ConfigError("choices only apply to enum fields")
        if self.kind == "range":
            if self.minimum is None and self.maximum is None:
                raise ConfigError("range field needs a minimum or a maximum")
            if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
                raise ConfigError("range minimum is greater than maximum")
        elif self.minimum is not None or self.maximum is not None:
            raise ConfigError("bounds only apply to range fields")


def resolve_config(
    layers: Mapping[str, Mapping[str, Any]],
    parents: Mapping[str, Sequence[str]],
    target: str,
    *,
    variables: Mapping[str, Any] | None = None,
) -> ResolvedConfig:
    """Resolve layer ``target`` with its inheritance chain, then interpolate it."""
    if not isinstance(target, str) or not target:
        raise ConfigError("target layer name must be a non-empty string")
    if not isinstance(layers, Mapping) or not isinstance(parents, Mapping):
        raise ConfigError("layers and parents must be mappings")
    variable_map: Mapping[str, Any] = {} if variables is None else variables
    if not isinstance(variable_map, Mapping):
        raise ConfigError("variables must be a mapping")

    order = _linearize(layers, parents, target)
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for name in order:
        _merge(values, _layer_mapping(layers, name), name, provenance, "")
    return ResolvedConfig(
        values=interpolate(values, variable_map),
        provenance=provenance,
        chain=tuple(order),
    )


def flatten(values: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``{dotted_key: leaf}`` for every non-mapping leaf of ``values``."""
    out: dict[str, Any] = {}
    _flatten_into(values, "", out)
    return out


def interpolate(values: Mapping[str, Any], variables: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``values`` with every ``${VAR}`` in string leaves replaced.

    Substitution is single pass: a value inserted for a variable is not scanned
    again.  Raises :class:`UnresolvedVariableError` for unknown names and
    :class:`ConfigError` for malformed or unterminated references.
    """
    return {key: _interp_node(value, variables, key) for key, value in values.items()}


def check_schema(values: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> tuple[SchemaIssue, ...]:
    """Return every schema issue for ``values``, sorted by dotted key.

    Schema keys are dotted paths.  A missing key is an issue only when the field
    is ``required``; absent optional keys are fine.
    """
    flat = flatten(values)
    issues: list[SchemaIssue] = []
    for key in sorted(schema):
        spec = schema[key]
        if not isinstance(spec, FieldSpec):
            raise ConfigError(f"schema entry {key!r} is not a FieldSpec")
        if key not in flat:
            if spec.required:
                issues.append(SchemaIssue(key, "missing", "required key is missing"))
            continue
        problem = _check_value(spec, flat[key])
        if problem is not None:
            issues.append(SchemaIssue(key, problem[0], problem[1]))
    return tuple(issues)


def validate_schema(values: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> None:
    """Raise :class:`ConfigValidationError` if :func:`check_schema` finds any issue."""
    issues = check_schema(values, schema)
    if issues:
        raise ConfigValidationError(issues)


def _linearize(layers: Mapping[str, Any], parents: Mapping[str, Any], target: str) -> list[str]:
    order: list[str] = []
    done: set[str] = set()
    stack: list[str] = []

    def visit(name: str) -> None:
        if name in done:
            return
        if name in stack:
            cycle = stack[stack.index(name) :] + [name]
            raise InheritanceCycleError("inheritance cycle: " + " -> ".join(cycle))
        if name not in layers:
            raise UnknownLayerError(f"unknown layer: {name!r}")
        stack.append(name)
        for parent in _parents_of(parents, name):
            visit(parent)
        stack.pop()
        done.add(name)
        order.append(name)

    visit(target)
    return order


def _parents_of(parents: Mapping[str, Any], name: str) -> list[str]:
    raw = parents.get(name, ())
    if isinstance(raw, str) or not isinstance(raw, Sequence):
        raise ConfigError(f"parents of {name!r} must be a list of layer names")
    result: list[str] = []
    for parent in raw:
        if not isinstance(parent, str) or not parent:
            raise ConfigError(f"parent of {name!r} must be a non-empty string")
        result.append(parent)
    return result


def _layer_mapping(layers: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = layers[name]
    if not isinstance(value, Mapping):
        raise ConfigError(f"layer {name!r} must be a mapping")
    return value


def _merge(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    provenance: dict[str, str],
    prefix: str,
) -> None:
    for key, value in source.items():
        if not isinstance(key, str) or not key or "." in key:
            raise ConfigError(f"invalid config key {prefix}{key!r} in layer {layer!r}")
        path = prefix + key
        if isinstance(value, Mapping):
            existing = target.get(key)
            if not isinstance(existing, dict):
                _drop_provenance(provenance, path)
                existing = {}
                target[key] = existing
            _merge(existing, value, layer, provenance, path + ".")
        else:
            _drop_provenance(provenance, path)
            target[key] = copy.deepcopy(value)
            provenance[path] = layer


def _drop_provenance(provenance: dict[str, str], path: str) -> None:
    prefix = path + "."
    for existing in list(provenance):
        if existing == path or existing.startswith(prefix):
            del provenance[existing]


def _flatten_into(values: Mapping[str, Any], prefix: str, out: dict[str, Any]) -> None:
    for key, value in values.items():
        path = prefix + str(key)
        if isinstance(value, Mapping):
            _flatten_into(value, path + ".", out)
        else:
            out[path] = value


def _interp_node(node: Any, variables: Mapping[str, Any], key: str) -> Any:
    if isinstance(node, Mapping):
        return {child: _interp_node(value, variables, f"{key}.{child}") for child, value in node.items()}
    if isinstance(node, str):
        return _interp_text(node, variables, key)
    return node


def _interp_text(text: str, variables: Mapping[str, Any], key: str) -> str:
    if "${" not in text:
        return text
    matches = list(_REF.finditer(text))
    if len(matches) != text.count("${"):
        raise ConfigError(f"malformed variable reference at {key}")

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if not _IDENT.fullmatch(name):
            raise ConfigError(f"malformed variable reference ${{{name}}} at {key}")
        if name not in variables:
            raise UnresolvedVariableError(f"unresolved variable ${{{name}}} at {key}")
        return str(variables[name])

    return _REF.sub(replace, text)


def _check_value(spec: FieldSpec, value: Any) -> tuple[str, str] | None:
    if spec.kind == "str":
        if not isinstance(value, str):
            return ("type", f"expected str, got {type(value).__name__}")
        return None
    if spec.kind == "bool":
        if not isinstance(value, bool):
            return ("type", f"expected bool, got {type(value).__name__}")
        return None
    if spec.kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            return ("type", f"expected int, got {type(value).__name__}")
        return None
    if spec.kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return ("type", f"expected float, got {type(value).__name__}")
        return None
    if spec.kind == "enum":
        if value not in spec.choices:
            return ("enum", f"value must be one of {list(spec.choices)!r}")
        return None
    # range
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return ("type", f"expected a number, got {type(value).__name__}")
    if spec.minimum is not None and value < spec.minimum:
        return ("range", f"value {value!r} is below minimum {spec.minimum!r}")
    if spec.maximum is not None and value > spec.maximum:
        return ("range", f"value {value!r} is above maximum {spec.maximum!r}")
    return None
