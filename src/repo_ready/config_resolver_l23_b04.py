"""Resolve multi-environment configuration through layered inheritance.

A configuration is described by named :class:`Layer` objects.  Each layer may
``extend`` one parent, so a typical setup is ``base`` <- ``staging`` <-
``production``.  :func:`resolve_config` walks the ``extends`` chain of the
requested environment, deep-merges the layers from the root ancestor down and
finally applies an optional override mapping on top (``base -> environment ->
override``):

- mappings merge key by key; any other value (scalars and lists) replaces
  whatever an earlier layer held at that path;
- every leaf is tracked in a provenance map from its dotted key path (for
  example ``"database.port"``) to the name of the layer that set it; the
  override mapping is reported as layer :data:`OVERRIDE_LAYER`;
- an ``extends`` chain that loops back on itself raises
  :class:`InheritanceCycleError` naming the cycle.

After merging, ``${VAR}`` references inside string values (including strings
nested in lists) are substituted from the supplied variables in a single pass.
Interpolation is fail-closed: an unknown variable or a malformed ``${``
reference raises :class:`UnresolvedVariableError` listing every offending
path, rather than leaving placeholders behind.  Interpolated values stay
strings; schema types are never coerced.

:func:`validate_schema` checks resolved values against :class:`FieldSpec`
entries keyed by dotted path, supporting ``str``, ``int``, ``float``, ``bool``
and ``enum`` types, inclusive numeric ranges and required keys.

Keys must be non-empty strings without dots so that dotted paths stay
unambiguous.  Only the standard library is used.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "OVERRIDE_LAYER",
    "ConfigResolutionError",
    "FieldSpec",
    "InheritanceCycleError",
    "Layer",
    "ResolvedConfig",
    "SchemaViolation",
    "UnresolvedVariableError",
    "iter_leaves",
    "resolve_chain",
    "resolve_config",
    "validate_schema",
]

OVERRIDE_LAYER = "override"

FIELD_TYPES = ("str", "int", "float", "bool", "enum")
_NUMERIC_TYPES = ("int", "float")

_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_ABSENT = object()


class ConfigResolutionError(ValueError):
    """Raised when layers cannot be resolved into one configuration."""


class InheritanceCycleError(ConfigResolutionError):
    """Raised when an ``extends`` chain loops; ``cycle`` lists the loop."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("inheritance cycle: " + " -> ".join(cycle))
        self.cycle = cycle


class UnresolvedVariableError(ConfigResolutionError):
    """Raised when interpolation leaves references unresolved.

    ``unresolved`` holds sorted ``(path, layer, reference)`` triples, where
    ``reference`` is the variable name or the malformed text.
    """

    def __init__(self, unresolved: tuple[tuple[str, str, str], ...]) -> None:
        details = ", ".join(
            f"{path} ({layer}): {reference}" for path, layer, reference in unresolved
        )
        super().__init__(f"unresolved variables: {details}")
        self.unresolved = unresolved


@dataclass(frozen=True)
class Layer:
    """One configuration layer and the optional name of the layer it extends."""

    values: Mapping[str, Any]
    extends: str | None = None


@dataclass(frozen=True)
class ResolvedConfig:
    """The merged configuration for one environment.

    ``raw`` holds the merged values before interpolation and ``values`` after
    it.  ``chain`` lists the applied layers from root to override.
    ``provenance`` maps each leaf's dotted path to the layer that set it.
    ``inherited_paths`` holds every path (leaves and intermediate mappings)
    defined before the override was applied, and ``override_paths`` the leaf
    paths the override set.
    """

    environment: str
    chain: tuple[str, ...]
    values: dict[str, Any]
    raw: dict[str, Any]
    provenance: dict[str, str]
    inherited_paths: frozenset[str] = frozenset()
    override_paths: frozenset[str] = frozenset()


@dataclass(frozen=True)
class FieldSpec:
    """Schema entry for one dotted path.

    ``type`` is one of ``str``, ``int``, ``float``, ``bool`` or ``enum``.
    ``choices`` lists the allowed values of an ``enum``; ``minimum`` and
    ``maximum`` bound ``int`` and ``float`` values inclusively.
    """

    type: str
    required: bool = False
    choices: tuple[Any, ...] = field(default_factory=tuple)
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in FIELD_TYPES:
            raise ValueError(f"unknown field type: {self.type!r}")
        if (self.type == "enum") != bool(self.choices):
            raise ValueError("choices are required for, and only allowed on, enum fields")
        has_range = self.minimum is not None or self.maximum is not None
        if has_range and self.type not in _NUMERIC_TYPES:
            raise ValueError("ranges are only allowed on int and float fields")


@dataclass(frozen=True)
class SchemaViolation:
    """One schema check failure; ``code`` is missing, type, enum or range."""

    path: str
    code: str
    message: str


def resolve_chain(layers: Mapping[str, Layer], environment: str) -> tuple[str, ...]:
    """Return the layer names from the root ancestor down to ``environment``.

    Raises :class:`ConfigResolutionError` for an unknown layer and
    :class:`InheritanceCycleError` when the ``extends`` chain loops.
    """
    chain: list[str] = []
    name: str | None = environment
    while name is not None:
        if name in chain:
            raise InheritanceCycleError(tuple(chain[chain.index(name) :]) + (name,))
        if name not in layers:
            raise ConfigResolutionError(f"unknown layer: {name!r}")
        chain.append(name)
        name = layers[name].extends
    return tuple(reversed(chain))


def resolve_config(
    layers: Mapping[str, Layer],
    environment: str,
    override: Mapping[str, Any] | None = None,
    variables: Mapping[str, str] | None = None,
) -> ResolvedConfig:
    """Merge the chain of ``environment``, apply ``override`` and interpolate.

    Raises :class:`InheritanceCycleError` for looping chains,
    :class:`UnresolvedVariableError` for unresolved ``${VAR}`` references and
    :class:`ConfigResolutionError` for unknown layers, invalid keys or a chain
    layer that reuses the reserved :data:`OVERRIDE_LAYER` name.
    """
    chain = resolve_chain(layers, environment)
    if OVERRIDE_LAYER in chain:
        raise ConfigResolutionError(f"layer name {OVERRIDE_LAYER!r} is reserved")

    raw: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for name in chain:
        _merge_into(raw, layers[name].values, name, "", provenance)

    inherited_paths = frozenset(path for path, _ in _iter_paths(raw))
    override_paths: frozenset[str] = frozenset()
    if override is not None:
        _merge_into(raw, override, OVERRIDE_LAYER, "", provenance)
        override_paths = frozenset(path for path, _ in iter_leaves(override))
        chain += (OVERRIDE_LAYER,)

    unresolved: list[tuple[str, str, str]] = []
    values = {
        key: _interpolate(value, key, variables or {}, provenance, unresolved)
        for key, value in raw.items()
    }
    if unresolved:
        raise UnresolvedVariableError(tuple(sorted(unresolved)))

    return ResolvedConfig(
        environment=environment,
        chain=chain,
        values=values,
        raw=raw,
        provenance=provenance,
        inherited_paths=inherited_paths,
        override_paths=override_paths,
    )


def iter_leaves(values: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Yield ``(dotted_path, value)`` for every non-mapping leaf, sorted by key."""
    for path, value in _iter_paths(values, prefix):
        if not isinstance(value, Mapping):
            yield path, value


def validate_schema(
    values: Mapping[str, Any], schema: Mapping[str, FieldSpec]
) -> list[SchemaViolation]:
    """Check ``values`` against ``schema`` and return violations sorted by path.

    Absent optional keys are skipped; absent required keys yield a ``missing``
    violation.  Booleans never satisfy ``int`` or ``float``, while integers do
    satisfy ``float``.
    """
    violations: list[SchemaViolation] = []
    for path in sorted(schema):
        spec = schema[path]
        value = _lookup(values, path)
        if value is _ABSENT:
            if spec.required:
                violations.append(SchemaViolation(path, "missing", "required key is missing"))
            continue
        violation = _check_value(path, value, spec)
        if violation is not None:
            violations.append(violation)
    return violations


def _merge_into(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    prefix: str,
    provenance: dict[str, str],
) -> None:
    for key, value in source.items():
        if not isinstance(key, str) or not key or "." in key:
            raise ConfigResolutionError(
                f"invalid key {key!r} under {prefix or '<root>'!r} in layer {layer!r}"
            )
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping):
            if not isinstance(target.get(key), dict):
                _drop_provenance(provenance, path)
                target[key] = {}
            _merge_into(target[key], value, layer, path, provenance)
        else:
            _drop_provenance(provenance, path)
            target[key] = copy.deepcopy(value)
            provenance[path] = layer


def _drop_provenance(provenance: dict[str, str], path: str) -> None:
    nested = path + "."
    for existing in [p for p in provenance if p == path or p.startswith(nested)]:
        del provenance[existing]


def _iter_paths(values: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    for key in sorted(values):
        path = f"{prefix}.{key}" if prefix else key
        value = values[key]
        yield path, value
        if isinstance(value, Mapping):
            yield from _iter_paths(value, path)


def _lookup(values: Mapping[str, Any], path: str) -> Any:
    current: Any = values
    for key in path.split("."):
        if not isinstance(current, Mapping) or key not in current:
            return _ABSENT
        current = current[key]
    return current


def _interpolate(
    value: Any,
    path: str,
    variables: Mapping[str, str],
    provenance: Mapping[str, str],
    unresolved: list[tuple[str, str, str]],
) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _interpolate(item, f"{path}.{key}", variables, provenance, unresolved)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_interpolate(item, path, variables, provenance, unresolved) for item in value]
    if not isinstance(value, str):
        return value

    layer = provenance.get(path, "")

    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in variables:
            unresolved.append((path, layer, name))
            return ""
        return str(variables[name])

    result = _VARIABLE.sub(substitute, value)
    leftover = _VARIABLE.sub("", value)
    if "${" in leftover:
        unresolved.append((path, layer, leftover[leftover.index("${") :]))
    return result


def _check_value(path: str, value: Any, spec: FieldSpec) -> SchemaViolation | None:
    if spec.type == "enum":
        if value not in spec.choices:
            return SchemaViolation(path, "enum", f"{value!r} is not one of {list(spec.choices)!r}")
        return None

    if spec.type == "str":
        valid = isinstance(value, str)
    elif spec.type == "bool":
        valid = isinstance(value, bool)
    elif spec.type == "int":
        valid = isinstance(value, int) and not isinstance(value, bool)
    else:
        valid = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not valid:
        return SchemaViolation(
            path, "type", f"expected {spec.type}, got {type(value).__name__}"
        )

    if spec.minimum is not None and value < spec.minimum:
        return SchemaViolation(path, "range", f"{value!r} is below minimum {spec.minimum!r}")
    if spec.maximum is not None and value > spec.maximum:
        return SchemaViolation(path, "range", f"{value!r} is above maximum {spec.maximum!r}")
    return None
