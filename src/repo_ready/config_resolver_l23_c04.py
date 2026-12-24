"""Resolve layered configuration with inheritance, provenance and schemas.

A configuration is described by named :class:`Layer` objects.  Each layer has
a kind (``"base"``, ``"environment"`` or ``"override"``) and may ``extend``
another layer, so a typical chain reads ``base -> environment -> override``.
:func:`resolve_config` walks the ``extends`` links from a target layer back to
its root, rejecting unknown parents, cycles and chains whose kinds run
backwards, then deep-merges the layers root first:

- nested mappings merge key by key;
- any other value (scalars and lists alike) replaces what was inherited.

The result records, for every leaf, the dotted key path and the name of the
layer that set it.

:func:`interpolate` substitutes ``${VAR}`` references in string values from a
variable mapping.  It fails closed: any unknown, malformed or unterminated
reference raises :class:`UnresolvedVariableError` listing every offending path.

:func:`validate_schema` checks values against :class:`FieldSpec` entries
keyed by dotted path, supporting ``str``, ``int``, ``float``, ``bool`` and
``enum`` types, inclusive numeric ranges and required keys.

Only the standard library is used.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "BASE",
    "ENVIRONMENT",
    "OVERRIDE",
    "REFERENCE_PATTERN",
    "ConfigResolutionError",
    "FieldSpec",
    "InheritanceCycleError",
    "Layer",
    "LayerKind",
    "ResolvedConfig",
    "SchemaViolation",
    "UnresolvedVariableError",
    "flatten",
    "interpolate",
    "resolve_config",
    "validate_schema",
]

BASE: Literal["base"] = "base"
ENVIRONMENT: Literal["environment"] = "environment"
OVERRIDE: Literal["override"] = "override"

LayerKind = Literal["base", "environment", "override"]
FieldType = Literal["str", "int", "float", "bool", "enum"]
ViolationCode = Literal["required", "type", "enum", "range"]

_KIND_RANK = {BASE: 0, ENVIRONMENT: 1, OVERRIDE: 2}
_FIELD_TYPES = ("str", "int", "float", "bool", "enum")
_NUMERIC_TYPES = ("int", "float")

REFERENCE_PATTERN = re.compile(r"\$\{([^{}]*)\}")
_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_ABSENT = object()


class ConfigResolutionError(ValueError):
    """Raised when layers cannot be resolved into a configuration."""


class InheritanceCycleError(ConfigResolutionError):
    """Raised when ``extends`` links loop back on themselves.

    ``cycle`` lists the layer names along the loop, starting and ending with
    the same name.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("inheritance cycle: " + " -> ".join(cycle))


class UnresolvedVariableError(ConfigResolutionError):
    """Raised when ``${VAR}`` references cannot be resolved.

    ``unresolved`` holds sorted ``(path, reference)`` pairs.
    """

    def __init__(self, unresolved: tuple[tuple[str, str], ...]) -> None:
        self.unresolved = unresolved
        details = ", ".join(f"{path}: {reference}" for path, reference in unresolved)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class Layer:
    """One named configuration layer, optionally extending a parent layer."""

    name: str
    kind: LayerKind
    values: Mapping[str, Any]
    extends: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Layer name must be a non-empty string")
        if self.kind not in _KIND_RANK:
            raise ValueError(f"unknown Layer kind: {self.kind!r}")
        if not isinstance(self.values, Mapping):
            raise TypeError(f"Layer {self.name!r} values must be a mapping")


@dataclass(frozen=True)
class ResolvedConfig:
    """The merged configuration of an inheritance chain.

    ``provenance`` maps each leaf's dotted path to the name of the layer that
    set it; ``chain`` lists the merged layers root first.
    """

    values: dict[str, Any]
    provenance: dict[str, str]
    chain: tuple[Layer, ...]


@dataclass(frozen=True)
class FieldSpec:
    """Schema entry for one dotted key path.

    ``choices`` applies to ``enum`` fields; ``minimum`` and ``maximum`` are
    inclusive bounds for ``int`` and ``float`` fields.
    """

    type: FieldType
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in _FIELD_TYPES:
            raise ValueError(f"unknown FieldSpec type: {self.type!r}")
        if (self.type == "enum") != bool(self.choices):
            raise ValueError("choices are required for enum fields and only for them")
        has_range = self.minimum is not None or self.maximum is not None
        if has_range and self.type not in _NUMERIC_TYPES:
            raise ValueError("minimum and maximum apply only to int and float fields")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("minimum must not exceed maximum")


@dataclass(frozen=True)
class SchemaViolation:
    """One value that does not satisfy its :class:`FieldSpec`."""

    path: str
    code: ViolationCode
    message: str


def resolve_config(layers: Sequence[Layer], target: str) -> ResolvedConfig:
    """Deep-merge the inheritance chain ending at the ``target`` layer.

    Raises :class:`InheritanceCycleError` when ``extends`` links loop and
    :class:`ConfigResolutionError` for duplicate layer names, unknown layers,
    chains whose kinds run backwards (for example a base extending an
    override) or keys that are not non-empty strings free of dots.
    """
    by_name: dict[str, Layer] = {}
    for layer in layers:
        if layer.name in by_name:
            raise ConfigResolutionError(f"duplicate layer name: {layer.name!r}")
        by_name[layer.name] = layer

    chain = _inheritance_chain(by_name, target)
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer in chain:
        _merge(values, provenance, layer.values, layer.name, "")
    return ResolvedConfig(values, dict(sorted(provenance.items())), chain)


def flatten(values: Mapping[str, Any]) -> dict[str, Any]:
    """Return every leaf of nested ``values`` keyed by dotted path, sorted."""
    leaves: dict[str, Any] = {}
    _collect_leaves(values, "", leaves)
    return dict(sorted(leaves.items()))


def interpolate(values: Mapping[str, Any], variables: Mapping[str, str]) -> dict[str, Any]:
    """Return a copy of ``values`` with ``${VAR}`` references substituted.

    References are replaced in strings, including strings nested in lists,
    in a single pass: substituted text is not scanned again.  Raises
    :class:`UnresolvedVariableError` naming every unknown, malformed or
    unterminated reference.
    """
    unresolved: list[tuple[str, str]] = []
    result = _interpolate_node(values, variables, "", unresolved)
    if unresolved:
        raise UnresolvedVariableError(tuple(sorted(set(unresolved))))
    return result


def validate_schema(
    values: Mapping[str, Any],
    schema: Mapping[str, FieldSpec],
) -> list[SchemaViolation]:
    """Check ``values`` against ``schema`` and return violations sorted by path.

    Absent keys are only reported when their spec is ``required``.  ``bool``
    never satisfies ``int`` or ``float``; ``int`` satisfies ``float``.
    """
    violations: list[SchemaViolation] = []
    for path in sorted(schema):
        spec = schema[path]
        value = _lookup(values, path)
        if value is _ABSENT:
            if spec.required:
                violations.append(
                    SchemaViolation(path, "required", "required key is missing")
                )
            continue
        violation = _check_value(path, value, spec)
        if violation is not None:
            violations.append(violation)
    return violations


def _inheritance_chain(by_name: Mapping[str, Layer], target: str) -> tuple[Layer, ...]:
    chain: list[Layer] = []
    position: dict[str, int] = {}
    name: str | None = target
    while name is not None:
        if name in position:
            loop = [layer.name for layer in chain[position[name]:]]
            raise InheritanceCycleError(tuple(loop) + (name,))
        layer = by_name.get(name)
        if layer is None:
            raise ConfigResolutionError(f"unknown layer: {name!r}")
        if chain and _KIND_RANK[layer.kind] > _KIND_RANK[chain[-1].kind]:
            raise ConfigResolutionError(
                f"{chain[-1].kind} layer {chain[-1].name!r} cannot extend "
                f"{layer.kind} layer {layer.name!r}"
            )
        position[name] = len(chain)
        chain.append(layer)
        name = layer.extends
    chain.reverse()
    return tuple(chain)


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
            existing = target.get(key)
            if not isinstance(existing, dict):
                _drop_provenance(provenance, path)
                existing = target[key] = {}
            _merge(existing, provenance, value, layer, path)
        else:
            _drop_provenance(provenance, path)
            target[key] = copy.deepcopy(value)
            provenance[path] = layer


def _drop_provenance(provenance: dict[str, str], path: str) -> None:
    nested = path + "."
    for recorded in [p for p in provenance if p == path or p.startswith(nested)]:
        del provenance[recorded]


def _join(prefix: str, key: object) -> str:
    if not isinstance(key, str) or not key or "." in key:
        raise ConfigResolutionError(
            f"config keys must be non-empty strings without dots, got {key!r}"
            + (f" under {prefix!r}" if prefix else "")
        )
    return f"{prefix}.{key}" if prefix else key


def _collect_leaves(values: Mapping[str, Any], prefix: str, leaves: dict[str, Any]) -> None:
    for key, value in values.items():
        path = _join(prefix, key)
        if isinstance(value, Mapping):
            _collect_leaves(value, path, leaves)
        else:
            leaves[path] = value


def _lookup(values: Mapping[str, Any], path: str) -> Any:
    node: Any = values
    for key in path.split("."):
        if not isinstance(node, Mapping) or key not in node:
            return _ABSENT
        node = node[key]
    return node


def _interpolate_node(
    node: Any,
    variables: Mapping[str, str],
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
    return copy.deepcopy(node)


def _interpolate_string(
    text: str,
    variables: Mapping[str, str],
    path: str,
    unresolved: list[tuple[str, str]],
) -> str:
    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if _VARIABLE_NAME.match(name) and name in variables:
            return str(variables[name])
        unresolved.append((path, match.group(0)))
        return match.group(0)

    result = REFERENCE_PATTERN.sub(substitute, text)
    remainder = REFERENCE_PATTERN.sub("", text)
    if "${" in remainder:
        unresolved.append((path, remainder[remainder.index("${"):]))
    return result


def _check_value(path: str, value: Any, spec: FieldSpec) -> SchemaViolation | None:
    if spec.type == "enum":
        if not any(type(choice) is type(value) and choice == value for choice in spec.choices):
            return SchemaViolation(
                path, "enum", f"value {value!r} is not one of {list(spec.choices)!r}"
            )
        return None
    if not _matches_type(value, spec.type):
        return SchemaViolation(
            path, "type", f"expected {spec.type}, got {type(value).__name__}"
        )
    if spec.minimum is not None and value < spec.minimum:
        return SchemaViolation(path, "range", f"value {value!r} is below minimum {spec.minimum!r}")
    if spec.maximum is not None and value > spec.maximum:
        return SchemaViolation(path, "range", f"value {value!r} is above maximum {spec.maximum!r}")
    return None


def _matches_type(value: Any, field_type: FieldType) -> bool:
    if field_type == "bool":
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False
    if field_type == "int":
        return isinstance(value, int)
    if field_type == "float":
        return isinstance(value, (int, float))
    return isinstance(value, str)
