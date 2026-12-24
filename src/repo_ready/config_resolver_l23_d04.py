"""Resolve layered multi-environment configuration with provenance.

Configuration is supplied as named layers, each a nested mapping.  A layer may
name its parent through the reserved ``"extends"`` key, which builds an
inheritance chain such as ``base -> production -> override``.
:func:`resolve_config` walks the chain from the requested layer to its root,
rejecting unknown parents and inheritance cycles, then deep-merges the layers
from the root outwards:

- mappings are merged key by key, recursively;
- any other value (scalars, lists) replaces whatever the parent held.

Every leaf of the merged result carries provenance: the name of the layer
that last set it, keyed by its dotted path (``"db.host"``).

:func:`validate_schema` checks resolved values against a typed schema of
:class:`FieldSpec` entries (``str``, ``int``, ``float``, ``bool``, ``enum``
with optional ``minimum``/``maximum`` range and ``required`` flags), and
:func:`interpolate` substitutes ``${VAR}`` references in string values,
failing closed with :class:`UnresolvedVariableError` when any reference cannot
be resolved or is malformed.

Results are deterministic: violations and errors are sorted by dotted path.
Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "EXTENDS_KEY",
    "ConfigResolutionError",
    "FieldSpec",
    "FieldType",
    "InheritanceCycleError",
    "ResolvedConfig",
    "SchemaViolation",
    "UnresolvedVariableError",
    "flatten",
    "interpolate",
    "resolve_config",
    "validate_schema",
]

EXTENDS_KEY = "extends"

FieldType = Literal["str", "int", "float", "bool", "enum"]

_FIELD_TYPES = ("str", "int", "float", "bool", "enum")
_REFERENCE = re.compile(r"\$\{([^}]*)\}")
_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_MISSING = object()


class ConfigResolutionError(ValueError):
    """Raised when a layer set cannot be resolved into one configuration."""


class InheritanceCycleError(ConfigResolutionError):
    """Raised when ``extends`` references form a cycle.

    ``cycle`` lists the layer names along the cycle, starting and ending with
    the same layer, e.g. ``("a", "b", "a")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("inheritance cycle: " + " -> ".join(cycle))


class UnresolvedVariableError(ValueError):
    """Raised when ``${VAR}`` references cannot be resolved.

    ``unresolved`` holds sorted ``(dotted_path, reference)`` pairs for every
    offending reference, so all problems are reported at once.
    """

    def __init__(self, unresolved: tuple[tuple[str, str], ...]) -> None:
        self.unresolved = unresolved
        details = ", ".join(f"{path}: ${{{name}}}" for path, name in unresolved)
        super().__init__(f"unresolved variables: {details}")


@dataclass(frozen=True)
class ResolvedConfig:
    """The merged result of one inheritance chain.

    ``chain`` lists layer names from the root to the requested layer.
    ``values`` is the merged nested mapping (without ``extends`` keys),
    ``provenance`` maps each leaf's dotted path to the layer that set it, and
    ``layer_paths`` maps each layer in the chain to the leaf paths it defines.
    """

    chain: tuple[str, ...]
    values: dict[str, Any]
    provenance: dict[str, str]
    layer_paths: dict[str, frozenset[str]]

    @property
    def target(self) -> str:
        """The layer the chain was resolved for."""
        return self.chain[-1]


@dataclass(frozen=True)
class FieldSpec:
    """Schema entry for one dotted key path.

    ``choices`` applies to ``enum`` fields; ``minimum`` and ``maximum`` are
    inclusive bounds applied to ``int`` and ``float`` fields.
    """

    type: FieldType
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in _FIELD_TYPES:
            raise ValueError(f"unknown field type: {self.type!r}")
        if self.type == "enum" and not self.choices:
            raise ValueError("enum fields need at least one choice")


@dataclass(frozen=True)
class SchemaViolation:
    """One schema check failure.

    ``code`` is one of ``"required"``, ``"type"``, ``"enum"`` or ``"range"``.
    """

    path: str
    code: str
    message: str


def resolve_config(layers: Mapping[str, Mapping[str, Any]], target: str) -> ResolvedConfig:
    """Resolve ``target`` by deep-merging its ``extends`` chain root-first."""
    chain = _inheritance_chain(layers, target)
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    layer_paths: dict[str, frozenset[str]] = {}
    for name in chain:
        data = {key: value for key, value in layers[name].items() if key != EXTENDS_KEY}
        _merge(values, data, name, "", provenance)
        layer_paths[name] = frozenset(flatten(data))
    return ResolvedConfig(chain, values, dict(sorted(provenance.items())), layer_paths)


def flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Return the leaves of a nested mapping keyed by sorted dotted paths."""
    leaves: dict[str, Any] = {}
    for key in sorted(values):
        path = _join(prefix, key)
        value = values[key]
        if isinstance(value, Mapping):
            leaves.update(flatten(value, path))
        else:
            leaves[path] = value
    return leaves


def validate_schema(values: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> list[SchemaViolation]:
    """Check ``values`` against ``schema``; return violations sorted by path."""
    violations = []
    for path in sorted(schema):
        spec = schema[path]
        value = _lookup(values, path)
        if value is _MISSING:
            if spec.required:
                violations.append(SchemaViolation(path, "required", "required key is missing"))
            continue
        violation = _check_field(path, value, spec)
        if violation is not None:
            violations.append(violation)
    return violations


def interpolate(values: Mapping[str, Any], variables: Mapping[str, str]) -> dict[str, Any]:
    """Return a copy of ``values`` with ``${VAR}`` references substituted.

    References are looked up in ``variables``.  Missing variables, invalid
    names and unterminated ``${`` all raise :class:`UnresolvedVariableError`;
    no partially interpolated result is ever returned.
    """
    unresolved: list[tuple[str, str]] = []
    result = _interpolate_value(values, variables, "", unresolved)
    if unresolved:
        raise UnresolvedVariableError(tuple(sorted(unresolved)))
    return result


def _inheritance_chain(layers: Mapping[str, Mapping[str, Any]], target: str) -> tuple[str, ...]:
    chain: list[str] = []
    current: str | None = target
    while current is not None:
        if current in chain:
            raise InheritanceCycleError(tuple(chain[chain.index(current):]) + (current,))
        if current not in layers:
            raise ConfigResolutionError(f"unknown layer: {current!r}")
        chain.append(current)
        parent = layers[current].get(EXTENDS_KEY)
        if parent is not None and not isinstance(parent, str):
            raise ConfigResolutionError(f"layer {current!r}: {EXTENDS_KEY!r} must be a layer name")
        current = parent
    return tuple(reversed(chain))


def _merge(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    prefix: str,
    provenance: dict[str, str],
) -> None:
    for key, value in source.items():
        path = _join(prefix, key)
        existing = target.get(key)
        if isinstance(value, Mapping) and isinstance(existing, dict):
            _merge(existing, value, layer, path, provenance)
            continue
        _forget(provenance, path)
        if isinstance(value, Mapping):
            target[key] = {}
            _merge(target[key], value, layer, path, provenance)
        else:
            target[key] = value
            provenance[path] = layer


def _forget(provenance: dict[str, str], path: str) -> None:
    """Drop provenance for ``path`` and everything nested beneath it."""
    nested = path + "."
    for key in [key for key in provenance if key == path or key.startswith(nested)]:
        del provenance[key]


def _join(prefix: str, key: object) -> str:
    if not isinstance(key, str) or not key or "." in key:
        raise ConfigResolutionError(f"invalid key {key!r} under {prefix or '<root>'!r}")
    return f"{prefix}.{key}" if prefix else key


def _lookup(values: Mapping[str, Any], path: str) -> Any:
    current: Any = values
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


def _check_field(path: str, value: Any, spec: FieldSpec) -> SchemaViolation | None:
    if spec.type == "enum":
        if value not in spec.choices:
            return SchemaViolation(path, "enum", f"{value!r} is not one of {list(spec.choices)!r}")
        return None
    if not _is_type(value, spec.type):
        return SchemaViolation(path, "type", f"expected {spec.type}, got {type(value).__name__}")
    if spec.type in ("int", "float"):
        if spec.minimum is not None and value < spec.minimum:
            return SchemaViolation(path, "range", f"{value!r} is below minimum {spec.minimum!r}")
        if spec.maximum is not None and value > spec.maximum:
            return SchemaViolation(path, "range", f"{value!r} is above maximum {spec.maximum!r}")
    return None


def _is_type(value: Any, field_type: str) -> bool:
    if field_type == "bool":
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False
    if field_type == "int":
        return isinstance(value, int)
    if field_type == "float":
        return isinstance(value, (int, float))
    return isinstance(value, str)


def _interpolate_value(value: Any, variables: Mapping[str, str], path: str, unresolved: list[tuple[str, str]]) -> Any:
    if isinstance(value, Mapping):
        return {key: _interpolate_value(item, variables, _join(path, key), unresolved) for key, item in value.items()}
    if isinstance(value, list):
        return [_interpolate_value(item, variables, f"{path}[{index}]", unresolved) for index, item in enumerate(value)]
    if not isinstance(value, str):
        return value

    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if _VARIABLE_NAME.match(name) and name in variables:
            return str(variables[name])
        unresolved.append((path, name))
        return match.group(0)

    result = _REFERENCE.sub(substitute, value)
    if "${" in _REFERENCE.sub("", value):
        unresolved.append((path, "<unterminated>"))
    return result
