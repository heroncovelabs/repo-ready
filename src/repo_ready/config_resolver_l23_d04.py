"""Resolve multi-environment configuration layers with inheritance.

Layers are supplied as a mapping of layer name to a layer definition::

    {
        "base": {"values": {...}},
        "prod": {"extends": "base", "values": {...}},
        "prod-override": {"extends": "prod", "values": {...}},
    }

``resolve_config(layers, target)`` follows the ``extends`` links from
``target`` up to the root, then deep-merges the layer values from the root
down (base -> environment -> override).  Nested mappings are merged key by key;
any other value (scalars and lists alike) replaces what the earlier layers set.
A cycle in the ``extends`` links raises :class:`InheritanceCycleError` and an
unknown layer name raises :class:`UnknownLayerError`.

Every leaf of the merged configuration is attributed to the layer that last set
it; the provenance is keyed by exact dotted key path (``"db.pool.size"``).
Keys must therefore be non-empty strings without dots.

String values may reference variables as ``${NAME}``.  Interpolation is fail
closed: any reference that is not supplied, is malformed, or is left unclosed
raises :class:`UnresolvedVariableError` listing every offending path.

``validate_config(values, schema)`` checks a resolved configuration against a
schema of dotted paths to :class:`FieldSpec` and returns sorted
:class:`SchemaViolation` records.

Only the standard library is used.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "FIELD_TYPES",
    "ConfigResolutionError",
    "FieldSpec",
    "InheritanceCycleError",
    "ResolvedConfig",
    "SchemaViolation",
    "UnknownLayerError",
    "UnresolvedVariableError",
    "flatten_leaves",
    "interpolate",
    "lookup",
    "resolve_chain",
    "resolve_config",
    "validate_config",
]

FIELD_TYPES = ("str", "int", "float", "bool", "enum")

_PLACEHOLDER = re.compile(r"\$\{([^}]*)\}")
_VAR_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


class ConfigResolutionError(ValueError):
    """Raised when configuration layers cannot be resolved."""


class UnknownLayerError(ConfigResolutionError):
    """Raised when a target or ``extends`` link names a missing layer."""

    def __init__(self, name: str) -> None:
        super().__init__(f"unknown configuration layer: {name!r}")
        self.name = name


class InheritanceCycleError(ConfigResolutionError):
    """Raised when ``extends`` links form a cycle.

    ``cycle`` lists the layers in traversal order (child to parent) and ends
    with the layer that closes the loop, e.g. ``("a", "b", "a")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("inheritance cycle: " + " -> ".join(cycle))
        self.cycle = cycle


class UnresolvedVariableError(ConfigResolutionError):
    """Raised when ``${VAR}`` references cannot be resolved.

    ``unresolved`` holds sorted ``(path, variable)`` pairs.
    """

    def __init__(self, unresolved: tuple[tuple[str, str], ...]) -> None:
        details = ", ".join(f"{path}: ${{{name}}}" for path, name in unresolved)
        super().__init__(f"unresolved variables: {details}")
        self.unresolved = unresolved


@dataclass(frozen=True)
class ResolvedConfig:
    """The outcome of resolving one target layer.

    ``chain`` lists the layers from root to target.  ``raw`` is the merged
    configuration before interpolation and ``values`` after it.
    ``provenance`` maps each dotted leaf path to the layer that set it, and
    ``layer_paths`` maps each layer in the chain to the sorted leaf paths its
    own values define.
    """

    target: str
    chain: tuple[str, ...]
    raw: dict[str, Any]
    values: dict[str, Any]
    provenance: dict[str, str]
    layer_paths: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class FieldSpec:
    """Schema entry for one dotted configuration path.

    ``type`` is one of :data:`FIELD_TYPES`.  ``enum`` fields require
    ``choices``; ``minimum``/``maximum`` bound ``int`` and ``float`` fields
    inclusively.
    """

    type: str
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in FIELD_TYPES:
            raise ValueError(f"unknown field type: {self.type!r}")
        if self.type == "enum" and not self.choices:
            raise ValueError("enum fields require choices")
        has_range = self.minimum is not None or self.maximum is not None
        if has_range and self.type not in ("int", "float"):
            raise ValueError("range bounds apply only to int and float fields")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("minimum must not exceed maximum")


@dataclass(frozen=True, order=True)
class SchemaViolation:
    """One schema check failure; ``code`` is required, type, enum or range."""

    path: str
    code: str
    message: str


def resolve_chain(layers: Mapping[str, Mapping[str, Any]], target: str) -> tuple[str, ...]:
    """Return the inheritance chain of ``target`` ordered from root to target."""
    chain: list[str] = []
    positions: dict[str, int] = {}
    name: str | None = target
    while name is not None:
        if name not in layers:
            raise UnknownLayerError(name)
        if name in positions:
            raise InheritanceCycleError(tuple(chain[positions[name]:]) + (name,))
        positions[name] = len(chain)
        chain.append(name)
        parent = layers[name].get("extends")
        if parent is not None and not isinstance(parent, str):
            raise ConfigResolutionError(f"layer {name!r}: extends must be a layer name")
        name = parent
    return tuple(reversed(chain))


def resolve_config(
    layers: Mapping[str, Mapping[str, Any]],
    target: str,
    variables: Mapping[str, Any] | None = None,
) -> ResolvedConfig:
    """Merge the chain of ``target`` and interpolate ``${VAR}`` references."""
    chain = resolve_chain(layers, target)
    raw: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    layer_paths: dict[str, tuple[str, ...]] = {}
    for name in chain:
        values = layers[name].get("values", {})
        if not isinstance(values, Mapping):
            raise ConfigResolutionError(f"layer {name!r}: values must be a mapping")
        _merge(raw, provenance, values, name, "")
        layer_paths[name] = tuple(sorted(flatten_leaves(values)))
    return ResolvedConfig(
        target=target,
        chain=chain,
        raw=raw,
        values=interpolate(raw, variables or {}),
        provenance=dict(sorted(provenance.items())),
        layer_paths=layer_paths,
    )


def flatten_leaves(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Return ``{dotted_path: leaf_value}`` for every non-mapping leaf."""
    leaves: dict[str, Any] = {}
    for key, value in values.items():
        path = _join(prefix, key)
        if isinstance(value, Mapping):
            leaves.update(flatten_leaves(value, path))
        else:
            leaves[path] = value
    return leaves


def lookup(values: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    """Return ``(found, value)`` for a dotted ``path`` in nested mappings."""
    node: Any = values
    for key in path.split("."):
        if not isinstance(node, Mapping) or key not in node:
            return False, None
        node = node[key]
    return True, node


def interpolate(values: Any, variables: Mapping[str, Any]) -> Any:
    """Return a copy of ``values`` with every ``${VAR}`` substituted.

    Raises :class:`UnresolvedVariableError` if any reference is unresolved.
    """
    unresolved: list[tuple[str, str]] = []
    result = _interpolate_node(values, variables, "", unresolved)
    if unresolved:
        raise UnresolvedVariableError(tuple(sorted(set(unresolved))))
    return result


def validate_config(
    values: Mapping[str, Any], schema: Mapping[str, FieldSpec]
) -> list[SchemaViolation]:
    """Check ``values`` against ``schema`` and return sorted violations."""
    violations: list[SchemaViolation] = []
    for path, spec in schema.items():
        found, value = lookup(values, path)
        if not found:
            if spec.required:
                violations.append(
                    SchemaViolation(path, "required", "required key is missing")
                )
            continue
        violation = _check_value(path, spec, value)
        if violation is not None:
            violations.append(violation)
    return sorted(violations)


def _join(prefix: str, key: object) -> str:
    if not isinstance(key, str) or not key or "." in key:
        raise ConfigResolutionError(
            f"invalid key {key!r} under {prefix or '<root>'!r}: "
            "keys must be non-empty strings without dots"
        )
    return f"{prefix}.{key}" if prefix else key


def _merge(
    target: dict[str, Any],
    provenance: dict[str, str],
    values: Mapping[str, Any],
    layer: str,
    prefix: str,
) -> None:
    for key, value in values.items():
        path = _join(prefix, key)
        if isinstance(value, Mapping):
            if not isinstance(target.get(key), dict):
                _drop_provenance(provenance, path)
                target[key] = {}
            _merge(target[key], provenance, value, layer, path)
        else:
            _drop_provenance(provenance, path)
            target[key] = copy.deepcopy(value)
            provenance[path] = layer


def _drop_provenance(provenance: dict[str, str], path: str) -> None:
    nested = path + "."
    for existing in [p for p in provenance if p == path or p.startswith(nested)]:
        del provenance[existing]


def _interpolate_node(
    node: Any,
    variables: Mapping[str, Any],
    path: str,
    unresolved: list[tuple[str, str]],
) -> Any:
    if isinstance(node, Mapping):
        return {
            key: _interpolate_node(value, variables, _join(path, key), unresolved)
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [
            _interpolate_node(item, variables, f"{path}[{index}]", unresolved)
            for index, item in enumerate(node)
        ]
    if isinstance(node, str):
        return _interpolate_string(node, variables, path, unresolved)
    return node


def _interpolate_string(
    text: str,
    variables: Mapping[str, Any],
    path: str,
    unresolved: list[tuple[str, str]],
) -> str:
    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if _VAR_NAME.match(name) and name in variables:
            return str(variables[name])
        unresolved.append((path, name))
        return match.group(0)

    result = _PLACEHOLDER.sub(substitute, text)
    leftover = _PLACEHOLDER.sub("", text)
    if "${" in leftover:
        unresolved.append((path, leftover[leftover.index("${") + 2 :]))
    return result


def _check_value(path: str, spec: FieldSpec, value: Any) -> SchemaViolation | None:
    if spec.type == "enum":
        if value not in spec.choices:
            choices = ", ".join(repr(choice) for choice in spec.choices)
            return SchemaViolation(path, "enum", f"{value!r} is not one of: {choices}")
        return None
    if not _matches_type(spec.type, value):
        return SchemaViolation(
            path, "type", f"expected {spec.type}, got {type(value).__name__}"
        )
    if spec.minimum is not None and value < spec.minimum:
        return SchemaViolation(path, "range", f"{value!r} is below minimum {spec.minimum!r}")
    if spec.maximum is not None and value > spec.maximum:
        return SchemaViolation(path, "range", f"{value!r} is above maximum {spec.maximum!r}")
    return None


def _matches_type(type_name: str, value: Any) -> bool:
    if type_name == "bool":
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False
    if type_name == "int":
        return isinstance(value, int)
    if type_name == "float":
        return isinstance(value, (int, float))
    return isinstance(value, str)
