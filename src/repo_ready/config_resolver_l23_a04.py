"""Multi-environment configuration inheritance resolver.

A configuration is resolved from three layers merged in order:

``base`` -> ``environment`` -> ``override``

Mappings are deep-merged: nested mappings merge key by key, while any other
value (including lists) in a later layer replaces the earlier value.  Every
leaf key records which layer set it last (provenance).

Schema validation is optional: a schema maps dotted key paths to field specs
(``type`` in ``str``, ``int``, ``float``, ``bool``, ``enum``, ``range``,
``required`` flags).  Values of string leaves may reference ``${VAR}``
placeholders which are resolved from a mapping of variables; unresolved
variables raise :class:`UnresolvedVariableError` (fail-closed).

Inheritance cycles between environments raise :class:`InheritanceCycleError`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

LAYERS = ("base", "environment", "override")
FIELD_TYPES = ("str", "int", "float", "bool", "enum", "range")

_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigResolutionError(ValueError):
    """Base class for resolver errors."""


class InheritanceCycleError(ConfigResolutionError):
    """Raised when environment ``extends`` chains form a cycle."""


class UnresolvedVariableError(ConfigResolutionError):
    """Raised when a ``${VAR}`` placeholder has no value."""


class SchemaError(ConfigResolutionError):
    """Raised when a configuration value violates the schema."""


@dataclass(frozen=True)
class FieldSpec:
    """Typed specification of one dotted key path.

    ``type`` is one of :data:`FIELD_TYPES`.  ``choices`` is required for
    ``enum``; ``minimum`` and ``maximum`` (inclusive) bound ``range`` fields
    (and ``int``/``float`` fields when given).  ``required`` fields must be
    present in the resolved configuration.
    """

    type: str
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in FIELD_TYPES:
            raise SchemaError(f"unknown field type: {self.type!r}")
        if self.type == "enum" and not self.choices:
            raise SchemaError("enum field requires non-empty choices")
        if self.type == "range" and self.minimum is None and self.maximum is None:
            raise SchemaError("range field requires minimum or maximum")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise SchemaError("minimum must not exceed maximum")
        object.__setattr__(self, "choices", tuple(self.choices))


@dataclass(frozen=True)
class ResolvedConfig:
    """Result of :func:`resolve`.

    ``values`` is the flat mapping of dotted key paths to resolved values;
    ``provenance`` maps each dotted key path to the layer that set it;
    ``chain`` is the environment inheritance chain, root first.
    """

    environment: str
    chain: tuple[str, ...]
    values: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, str] = field(default_factory=dict)

    def get(self, dotted: str) -> Any:
        return self.values[dotted]


def flatten(data: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested mappings into dotted leaf paths.

    Empty nested mappings are kept as leaves so they remain visible.
    """
    flat: dict[str, Any] = {}
    for key, value in data.items():
        if not isinstance(key, str) or not key or "." in key:
            raise ConfigResolutionError(f"invalid key: {key!r}")
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping) and value:
            flat.update(flatten(value, path))
        else:
            flat[path] = value
    return flat


def deep_merge(
    base: Mapping[str, Any], overlay: Mapping[str, Any], layer: str
) -> tuple[dict[str, Any], dict[str, str]]:
    """Deep-merge ``overlay`` over ``base``; return merged data and provenance.

    Provenance maps every dotted leaf path to the layer that set it.
    Provenance entries from ``base`` keep their previous layer unless
    overwritten here, so callers should pass ``layer`` for the overlay.
    """
    merged: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for key, value in base.items():
        merged[key] = value
    for path in flatten(base):
        provenance[path] = "base"
    _merge_into(merged, provenance, overlay, layer, "")
    return merged, provenance


def _merge_into(
    target: dict[str, Any],
    provenance: dict[str, str],
    overlay: Mapping[str, Any],
    layer: str,
    prefix: str,
) -> None:
    for key, value in overlay.items():
        if not isinstance(key, str) or not key or "." in key:
            raise ConfigResolutionError(f"invalid key: {key!r}")
        path = f"{prefix}.{key}" if prefix else key
        existing = target.get(key)
        if isinstance(value, Mapping) and value and isinstance(existing, Mapping) and existing:
            nested = dict(existing)
            target[key] = nested
            _merge_into(nested, provenance, value, layer, path)
        else:
            if isinstance(value, Mapping):
                value = dict(value)
            target[key] = value
            _drop_prefix(provenance, path)
            for leaf in flatten({key: value}, prefix):
                provenance[leaf] = layer


def _drop_prefix(provenance: dict[str, str], path: str) -> None:
    for existing in list(provenance):
        if existing == path or existing.startswith(path + "."):
            del provenance[existing]


def resolve_chain(
    environments: Mapping[str, Mapping[str, Any]],
    extends: Mapping[str, str | None],
    environment: str,
) -> tuple[str, ...]:
    """Return the inheritance chain for ``environment``, root first.

    ``extends`` maps an environment name to its parent name (or ``None``).
    Unknown environments and parents, and cycles, raise
    :class:`ConfigResolutionError` or :class:`InheritanceCycleError`.
    """
    if environment not in environments:
        raise ConfigResolutionError(f"unknown environment: {environment!r}")
    chain: list[str] = []
    seen: set[str] = set()
    current: str | None = environment
    while current is not None:
        if current in seen:
            cycle = chain[chain.index(current):] + [current]
            raise InheritanceCycleError("inheritance cycle: " + " -> ".join(cycle))
        if current not in environments:
            raise ConfigResolutionError(f"unknown environment: {current!r}")
        seen.add(current)
        chain.append(current)
        current = extends.get(current)
    return tuple(reversed(chain))


def resolve(
    base: Mapping[str, Any],
    environments: Mapping[str, Mapping[str, Any]],
    extends: Mapping[str, str | None],
    environment: str,
    override: Mapping[str, Any] | None = None,
    variables: Mapping[str, str] | None = None,
    schema: Mapping[str, FieldSpec] | None = None,
) -> ResolvedConfig:
    """Resolve ``environment`` as base -> environment chain -> override.

    Each environment in the inheritance chain is merged in order, so a
    child environment overrides its parent.  The ``override`` layer is
    applied last.  ``${VAR}`` placeholders in string leaves are interpolated
    from ``variables``; a missing variable raises
    :class:`UnresolvedVariableError`.  When ``schema`` is given the resolved
    values are validated against it.
    """
    chain = resolve_chain(environments, extends, environment)
    merged: dict[str, Any] = dict(base)
    provenance: dict[str, str] = {path: "base" for path in flatten(base)}
    for name in chain:
        merged, provenance = _apply(merged, provenance, environments[name], name)
    if override:
        merged, provenance = _apply(merged, provenance, override, "override")

    values = {path: value for path, value in flatten(merged).items()}
    values = {path: interpolate(value, variables or {}, path) for path, value in values.items()}
    if schema is not None:
        validate(values, schema)
    return ResolvedConfig(
        environment=environment,
        chain=chain,
        values=dict(sorted(values.items())),
        provenance=dict(sorted((p, provenance.get(p, "base")) for p in values)),
    )


def _apply(
    merged: dict[str, Any],
    provenance: dict[str, str],
    overlay: Mapping[str, Any],
    layer: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    result = dict(merged)
    prov = dict(provenance)
    _merge_into(result, prov, overlay, layer, "")
    return result, prov


def interpolate(value: Any, variables: Mapping[str, str], path: str = "") -> Any:
    """Replace ``${VAR}`` placeholders in a string value.

    Non-string values are returned unchanged.  Raises
    :class:`UnresolvedVariableError` naming the dotted ``path`` and the
    variable when a placeholder has no entry in ``variables``.
    """
    if not isinstance(value, str):
        return value

    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in variables:
            where = f" at {path!r}" if path else ""
            raise UnresolvedVariableError(f"unresolved variable ${{{name}}}{where}")
        return str(variables[name])

    return _VAR_RE.sub(substitute, value)


def validate(values: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> None:
    """Validate flat ``values`` against ``schema``; raise :class:`SchemaError`.

    Errors are collected and reported sorted by dotted path.  Missing
    required fields and unknown schema-typed values are reported; keys not
    in the schema are ignored.
    """
    errors: list[str] = []
    for path in sorted(schema):
        spec = schema[path]
        if path not in values:
            if spec.required:
                errors.append(f"{path}: required key is missing")
            continue
        error = _check_value(values[path], spec)
        if error:
            errors.append(f"{path}: {error}")
    if errors:
        raise SchemaError("; ".join(errors))


def _check_value(value: Any, spec: FieldSpec) -> str | None:
    kind = spec.type
    if kind == "str":
        if not isinstance(value, str):
            return f"expected str, got {type(value).__name__}"
        return None
    if kind == "bool":
        if not isinstance(value, bool):
            return f"expected bool, got {type(value).__name__}"
        return None
    if kind in ("int", "float", "range"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"expected {'int' if kind == 'int' else 'number'}, got {type(value).__name__}"
        if kind == "int" and isinstance(value, float):
            return "expected int, got float"
        if spec.minimum is not None and value < spec.minimum:
            return f"{value} is below minimum {spec.minimum}"
        if spec.maximum is not None and value > spec.maximum:
            return f"{value} is above maximum {spec.maximum}"
        return None
    if kind == "enum":
        if value not in spec.choices:
            return f"{value!r} is not one of {list(spec.choices)!r}"
        return None
    return f"unsupported type {kind!r}"
