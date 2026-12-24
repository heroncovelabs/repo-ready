"""Resolve multi-environment configuration through layered inheritance.

A configuration is described by named :class:`ConfigLayer` objects.  Each
layer may ``extends`` another layer, forming a chain such as
``base -> production -> production-eu``.  :func:`resolve_config` walks the
chain from its root to the requested layer and deep-merges every layer on top
of the previous result:

- mappings merge recursively, key by key;
- any other value (scalars, lists, ``None``) replaces what was there before,
  and a mapping replacing a scalar (or the reverse) replaces it wholesale.

Every leaf of the merged result is attributed to the layer that last set it.
The provenance map uses exact dotted key paths (``"db.pool.size"``).  An
empty mapping counts as a leaf when nothing else is merged beneath it.

Inheritance cycles (``a extends b extends a``) and references to unknown
layers raise :class:`InheritanceCycleError` and :class:`UnknownLayerError`.

String values may reference variables as ``${NAME}``; ``$${`` escapes a
literal ``${``.  Interpolation is fail-closed: every reference that cannot be
resolved, and every malformed reference, is collected and reported in one
:class:`UnresolvedVariableError`, so no partially interpolated configuration
is ever returned.

:func:`validate_config` checks a resolved configuration against a schema of
:class:`FieldSpec` entries keyed by dotted path, supporting the ``str``,
``int``, ``float``, ``bool`` and ``enum`` types, numeric ranges and required
keys.

Only the standard library is used.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ConfigError",
    "ConfigLayer",
    "FieldSpec",
    "InheritanceCycleError",
    "ResolvedConfig",
    "SchemaViolation",
    "UnknownLayerError",
    "UnresolvedVariableError",
    "flatten",
    "get_path",
    "interpolate",
    "resolve_chain",
    "resolve_config",
    "validate_config",
]

_TYPES = ("str", "int", "float", "bool", "enum")
_REFERENCE = re.compile(r"\$\$\{|\$\{([A-Za-z_][A-Za-z0-9_.]*)\}|\$\{")
_ABSENT = object()


class ConfigError(Exception):
    """Base class for configuration resolution errors."""


class InheritanceCycleError(ConfigError):
    """Raised when layer inheritance forms a cycle.

    ``cycle`` lists the layer names along the cycle, starting and ending with
    the same name, e.g. ``("a", "b", "a")``.
    """

    def __init__(self, cycle: Sequence[str]) -> None:
        self.cycle = tuple(cycle)
        super().__init__("inheritance cycle: " + " -> ".join(self.cycle))


class UnknownLayerError(ConfigError):
    """Raised when a layer name (target or ``extends``) is not defined."""

    def __init__(self, name: str, referenced_by: str | None = None) -> None:
        self.name = name
        self.referenced_by = referenced_by
        if referenced_by is None:
            message = f"unknown layer: {name!r}"
        else:
            message = f"unknown layer {name!r} extended by {referenced_by!r}"
        super().__init__(message)


class UnresolvedVariableError(ConfigError):
    """Raised when ``${VAR}`` references cannot be resolved.

    ``missing`` holds sorted ``(path, variable)`` pairs.  A malformed
    reference (an unterminated ``${`` or an invalid name) is reported with the
    variable text ``"<malformed>"``.
    """

    def __init__(self, missing: Sequence[tuple[str, str]]) -> None:
        self.missing = tuple(sorted(set(missing)))
        details = ", ".join(f"{path}: ${{{name}}}" for path, name in self.missing)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class ConfigLayer:
    """One named configuration layer, optionally extending another layer."""

    name: str
    values: Mapping[str, Any]
    extends: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("ConfigLayer name must be a non-empty string")
        if self.extends is not None and (
            not isinstance(self.extends, str) or not self.extends
        ):
            raise ValueError("ConfigLayer extends must be a non-empty string or None")
        _check_mapping(self.values, self.name)


@dataclass(frozen=True)
class ResolvedConfig:
    """The merged result of a layer chain.

    ``values`` is the merged (and, if requested, interpolated) mapping;
    ``provenance`` maps each dotted leaf path to the layer that set it;
    ``chain`` lists the layers merged, root first.
    """

    values: dict[str, Any]
    provenance: dict[str, str]
    chain: tuple[str, ...]

    def layer_of(self, path: str) -> str | None:
        """Return the layer that set ``path``, or ``None`` if it is unset."""
        return self.provenance.get(path)


@dataclass(frozen=True)
class FieldSpec:
    """Schema entry for one dotted key path.

    ``type`` is one of ``str``, ``int``, ``float``, ``bool`` or ``enum``.
    ``choices`` is required for ``enum``; ``minimum``/``maximum`` bound
    ``int`` and ``float`` values inclusively.
    """

    type: str
    required: bool = False
    choices: tuple[Any, ...] | None = None
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in _TYPES:
            raise ValueError(f"unknown FieldSpec type: {self.type!r}")
        if self.type == "enum":
            if not self.choices:
                raise ValueError("enum FieldSpec needs non-empty choices")
            object.__setattr__(self, "choices", tuple(self.choices))
        elif self.choices is not None:
            raise ValueError("choices are only valid for enum FieldSpec")
        if (self.minimum is not None or self.maximum is not None) and self.type not in (
            "int",
            "float",
        ):
            raise ValueError("minimum/maximum are only valid for int or float")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("FieldSpec minimum exceeds maximum")


@dataclass(frozen=True, order=True)
class SchemaViolation:
    """One schema validation failure at a dotted key path."""

    path: str
    code: str
    message: str = field(compare=False)


def resolve_chain(
    layers: Mapping[str, ConfigLayer] | Sequence[ConfigLayer], target: str
) -> tuple[str, ...]:
    """Return the inheritance chain of ``target``, root layer first.

    Raises :class:`UnknownLayerError` for an undefined layer and
    :class:`InheritanceCycleError` when the ``extends`` links loop.
    """
    index = _index_layers(layers)
    if target not in index:
        raise UnknownLayerError(target)
    chain: list[str] = []
    seen: set[str] = set()
    current: str | None = target
    while current is not None:
        if current in seen:
            start = chain.index(current)
            raise InheritanceCycleError([*chain[start:], current])
        seen.add(current)
        chain.append(current)
        parent = index[current].extends
        if parent is not None and parent not in index:
            raise UnknownLayerError(parent, current)
        current = parent
    return tuple(reversed(chain))


def resolve_config(
    layers: Mapping[str, ConfigLayer] | Sequence[ConfigLayer],
    target: str,
    variables: Mapping[str, Any] | None = None,
    *,
    interpolate_values: bool = True,
) -> ResolvedConfig:
    """Deep-merge the chain ending at ``target`` and track provenance.

    With ``interpolate_values`` (the default) every ``${VAR}`` reference is
    replaced from ``variables``; an unresolved reference raises
    :class:`UnresolvedVariableError` (an absent ``variables`` mapping counts
    as empty).
    """
    index = _index_layers(layers)
    chain = resolve_chain(index, target)
    merged: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for name in chain:
        _merge_into(merged, index[name].values, name, "", provenance)
    if interpolate_values:
        merged = interpolate(merged, variables or {})
    return ResolvedConfig(
        values=merged,
        provenance=dict(sorted(provenance.items())),
        chain=chain,
    )


def interpolate(values: Mapping[str, Any], variables: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``values`` with ``${VAR}`` references substituted.

    Strings inside nested mappings and lists are processed.  Raises
    :class:`UnresolvedVariableError` listing every unresolvable reference.
    """
    missing: list[tuple[str, str]] = []
    result = _interpolate_node(values, variables, "", missing)
    if missing:
        raise UnresolvedVariableError(missing)
    return result


def flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested mappings into ``{dotted.path: leaf}`` sorted by path."""
    out: dict[str, Any] = {}
    _flatten_into(values, prefix, out)
    return dict(sorted(out.items()))


def get_path(values: Mapping[str, Any], path: str, default: Any = None) -> Any:
    """Return the value at dotted ``path`` or ``default`` when absent."""
    node: Any = values
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


def validate_config(
    values: Mapping[str, Any], schema: Mapping[str, FieldSpec]
) -> list[SchemaViolation]:
    """Validate ``values`` against ``schema``; return sorted violations.

    Codes: ``required`` (missing required key), ``type`` (wrong type),
    ``enum`` (value not among choices) and ``range`` (out of bounds).
    Optional keys that are absent are skipped.
    """
    violations: list[SchemaViolation] = []
    for path in sorted(schema):
        spec = schema[path]
        if not isinstance(spec, FieldSpec):
            raise TypeError(f"schema entry {path!r} must be a FieldSpec")
        value = get_path(values, path, _ABSENT)
        if value is _ABSENT:
            if spec.required:
                violations.append(
                    SchemaViolation(path, "required", f"{path} is required")
                )
            continue
        violations.extend(_check_value(path, value, spec))
    return sorted(violations)


def _check_value(path: str, value: Any, spec: FieldSpec) -> list[SchemaViolation]:
    if spec.type == "enum":
        if not any(type(value) is type(c) and value == c for c in spec.choices or ()):
            return [
                SchemaViolation(
                    path,
                    "enum",
                    f"{path} must be one of {list(spec.choices or ())!r}, got {value!r}",
                )
            ]
        return []
    if not _type_matches(value, spec.type):
        return [
            SchemaViolation(
                path,
                "type",
                f"{path} must be {spec.type}, got {type(value).__name__}",
            )
        ]
    if spec.minimum is not None and value < spec.minimum:
        return [
            SchemaViolation(path, "range", f"{path}={value!r} is below {spec.minimum!r}")
        ]
    if spec.maximum is not None and value > spec.maximum:
        return [
            SchemaViolation(path, "range", f"{path}={value!r} is above {spec.maximum!r}")
        ]
    return []


def _type_matches(value: Any, type_name: str) -> bool:
    if type_name == "str":
        return isinstance(value, str)
    if type_name == "bool":
        return isinstance(value, bool)
    if type_name == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    # float accepts ints too, but never bools
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _index_layers(
    layers: Mapping[str, ConfigLayer] | Sequence[ConfigLayer],
) -> dict[str, ConfigLayer]:
    if isinstance(layers, Mapping):
        index: dict[str, ConfigLayer] = {}
        for key, layer in layers.items():
            if not isinstance(layer, ConfigLayer):
                raise TypeError("layers must contain ConfigLayer objects")
            if key != layer.name:
                raise ValueError(f"layer key {key!r} does not match name {layer.name!r}")
            index[key] = layer
        return index
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a mapping or sequence of ConfigLayer")
    index = {}
    for layer in layers:
        if not isinstance(layer, ConfigLayer):
            raise TypeError("layers must contain ConfigLayer objects")
        if layer.name in index:
            raise ValueError(f"duplicate layer name: {layer.name!r}")
        index[layer.name] = layer
    return index


def _join(prefix: str, key: str) -> str:
    return f"{prefix}.{key}" if prefix else key


def _drop_subtree(provenance: dict[str, str], path: str) -> None:
    marker = path + "."
    for key in [k for k in provenance if k == path or k.startswith(marker)]:
        del provenance[key]


def _merge_into(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    prefix: str,
    provenance: dict[str, str],
) -> None:
    for key, value in source.items():
        path = _join(prefix, key)
        existing = target.get(key, _ABSENT)
        if isinstance(value, Mapping):
            if isinstance(existing, dict):
                if not value and not existing:
                    provenance[path] = layer
                _merge_into(existing, value, layer, path, provenance)
                continue
            _drop_subtree(provenance, path)
            fresh: dict[str, Any] = {}
            target[key] = fresh
            if not value:
                provenance[path] = layer
            _merge_into(fresh, value, layer, path, provenance)
            continue
        _drop_subtree(provenance, path)
        target[key] = copy.deepcopy(value)
        provenance[path] = layer


def _flatten_into(values: Mapping[str, Any], prefix: str, out: dict[str, Any]) -> None:
    for key, value in values.items():
        path = _join(prefix, key)
        if isinstance(value, Mapping) and value:
            _flatten_into(value, path, out)
        else:
            out[path] = value


def _interpolate_node(
    node: Any, variables: Mapping[str, Any], path: str, missing: list[tuple[str, str]]
) -> Any:
    if isinstance(node, Mapping):
        return {
            key: _interpolate_node(value, variables, _join(path, key), missing)
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [
            _interpolate_node(item, variables, f"{path}[{i}]", missing)
            for i, item in enumerate(node)
        ]
    if isinstance(node, str):
        return _interpolate_string(node, variables, path, missing)
    return node


def _interpolate_string(
    text: str, variables: Mapping[str, Any], path: str, missing: list[tuple[str, str]]
) -> str:
    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token == "$${":
            return "${"
        name = match.group(1)
        if name is None:
            missing.append((path, "<malformed>"))
            return token
        if name not in variables or variables[name] is None:
            missing.append((path, name))
            return token
        value = variables[name]
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)

    return _REFERENCE.sub(replace, text)


def _check_mapping(values: Any, where: str, prefix: str = "") -> None:
    if not isinstance(values, Mapping):
        raise TypeError(f"layer {where!r} values must be a mapping")
    for key, value in values.items():
        if not isinstance(key, str) or not key or "." in key:
            raise ValueError(
                f"layer {where!r} has invalid key {key!r} under {prefix or '<root>'!r}"
            )
        if isinstance(value, Mapping):
            _check_mapping(value, where, _join(prefix, key))
