"""Multi-environment configuration inheritance resolver.

Layers are merged in the order base -> environment -> override. Dictionaries
are deep-merged; any other value replaces the value from earlier layers.
Every leaf key records which layer last set it (provenance).

Inheritance is declared per layer with an ``extends`` list of layer names.
Cycles raise ``ConfigCycleError``. Typed schema fields are validated after
merging, and ``${VAR}`` references in string values are interpolated from a
mapping; unresolved references fail closed with ``InterpolationError``.

Errors never include host absolute paths or environment values.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping

BASE_LAYER = "base"
EXTENDS_KEY = "extends"
_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_TYPES = ("str", "int", "float", "bool", "enum", "range")


class ConfigError(ValueError):
    """Base class for resolver errors."""


class ConfigCycleError(ConfigError):
    """Raised when layer inheritance forms a cycle."""


class UnknownLayerError(ConfigError):
    """Raised when a layer extends or is requested but does not exist."""


class SchemaError(ConfigError):
    """Raised when a resolved value does not satisfy the schema."""


class InterpolationError(ConfigError):
    """Raised when a ``${VAR}`` reference cannot be resolved."""


@dataclass(frozen=True)
class Field:
    """Schema entry for a dotted key path.

    ``kind`` is one of str, int, float, bool, enum, range. ``choices`` applies to
    enum; ``minimum``/``maximum`` (inclusive) apply to int, float and range.
    """

    kind: str
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in _TYPES:
            raise SchemaError(f"unknown field type: {self.kind!r}")
        if self.kind == "enum" and not self.choices:
            raise SchemaError("enum field needs non-empty choices")
        if self.kind == "range":
            if self.minimum is None or self.maximum is None:
                raise SchemaError("range field needs minimum and maximum")
            if self.minimum > self.maximum:
                raise SchemaError("range minimum must not exceed maximum")


@dataclass(frozen=True)
class ResolvedConfig:
    """Result of resolving one environment.

    ``values`` is the flattened mapping of dotted key paths to final values.
    ``provenance`` maps each dotted key path to the layer name that set it.
    """

    environment: str
    values: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, str] = field(default_factory=dict)


def flatten(data: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Return leaf values keyed by dotted path. Empty dicts are leaves."""
    out: dict[str, Any] = {}
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping) and value:
            out.update(flatten(value, path))
        else:
            out[path] = value
    return out


def deep_merge(
    base: Mapping[str, Any],
    overlay: Mapping[str, Any],
    layer: str,
    provenance: dict[str, str],
    prefix: str = "",
) -> dict[str, Any]:
    """Deep-merge ``overlay`` onto ``base``, recording ``layer`` as provenance.

    Nested mappings merge key by key; any other overlay value replaces the base
    value. Provenance is keyed by full dotted path and updated for every leaf
    written by ``overlay``.
    """
    result: dict[str, Any] = {k: _copy(v) for k, v in base.items()}
    for key, value in overlay.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value, layer, provenance, path)
        else:
            result[key] = _copy(value)
            _mark(value, path, layer, provenance)
    return result


def _copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy(v) for v in value]
    return value


def _mark(value: Any, prefix: str, layer: str, provenance: dict[str, str]) -> None:
    if isinstance(value, Mapping) and value:
        for key, child in value.items():
            _mark(child, f"{prefix}.{key}", layer, provenance)
    else:
        provenance[prefix] = layer


def resolve_layers(
    layers: Mapping[str, Mapping[str, Any]], environment: str
) -> ResolvedConfig:
    """Resolve ``environment`` by merging its inheritance chain.

    ``layers`` maps layer names to raw dicts. A layer may declare
    ``extends`` as a list of parent layer names (merged in order before the
    layer itself). The implicit ``base`` layer is applied first unless
    ``environment`` is ``base``. Raises ``UnknownLayerError`` for missing
    layers and ``ConfigCycleError`` for inheritance cycles.
    """
    if not isinstance(environment, str) or not environment:
        raise UnknownLayerError("environment name must be a non-empty string")
    if environment not in layers:
        raise UnknownLayerError(f"unknown layer: {environment!r}")

    provenance: dict[str, str] = {}
    merged: dict[str, Any] = {}
    # The implicit base layer is applied first, then the environment chain.
    if environment != BASE_LAYER and BASE_LAYER in layers:
        merged = _apply(layers, BASE_LAYER, merged, provenance, [])
    merged = _apply(layers, environment, merged, provenance, [])
    return ResolvedConfig(
        environment=environment,
        values=flatten(merged),
        provenance=dict(sorted(provenance.items())),
    )


def _apply(
    layers: Mapping[str, Mapping[str, Any]],
    name: str,
    merged: dict[str, Any],
    provenance: dict[str, str],
    stack: list[str],
) -> dict[str, Any]:
    if name in stack:
        cycle = " -> ".join(stack[stack.index(name):] + [name])
        raise ConfigCycleError(f"inheritance cycle: {cycle}")
    if name not in layers:
        raise UnknownLayerError(f"unknown layer: {name!r}")
    raw = layers[name]
    extends = raw.get(EXTENDS_KEY, [])
    if not isinstance(extends, list) or not all(isinstance(e, str) for e in extends):
        raise UnknownLayerError(f"{name}.{EXTENDS_KEY} must be a list of layer names")
    body = {k: v for k, v in raw.items() if k != EXTENDS_KEY}
    current = dict(merged)
    for parent in extends:
        current = _apply(layers, parent, current, provenance, stack + [name])
    return deep_merge(current, body, name, provenance)


_SCHEMA_TYPES = {"str": str, "int": int, "float": (int, float), "bool": bool}


def validate_schema(values: Mapping[str, Any], schema: Mapping[str, Field]) -> None:
    """Check flattened ``values`` against ``schema``.

    Raises ``SchemaError`` naming the dotted key path for the first violation,
    checking keys in sorted order so the error is deterministic. Missing
    required keys and unknown keys are rejected too.
    """
    for key in sorted(schema):
        spec = schema[key]
        if key not in values:
            if spec.required:
                raise SchemaError(f"missing required key: {key}")
            continue
        _check_value(key, values[key], spec)
    for key in sorted(values):
        if key not in schema:
            raise SchemaError(f"unknown key: {key}")


def _check_value(key: str, value: Any, spec: Field) -> None:
    if spec.kind == "enum":
        if value not in spec.choices:
            raise SchemaError(f"{key} must be one of {list(spec.choices)!r}")
        return
    if spec.kind == "bool":
        if not isinstance(value, bool):
            raise SchemaError(f"{key} must be bool")
        return
    if spec.kind in ("int", "float", "range"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SchemaError(f"{key} must be a number")
        if spec.kind == "int" and not isinstance(value, int):
            raise SchemaError(f"{key} must be int")
        if spec.minimum is not None and value < spec.minimum:
            raise SchemaError(f"{key} must be >= {spec.minimum}")
        if spec.maximum is not None and value > spec.maximum:
            raise SchemaError(f"{key} must be <= {spec.maximum}")
        return
    if not isinstance(value, _SCHEMA_TYPES[spec.kind]) or isinstance(value, bool):
        raise SchemaError(f"{key} must be {spec.kind}")


def interpolate(values: Mapping[str, Any], variables: Mapping[str, str]) -> dict[str, Any]:
    """Replace ``${VAR}`` references in string values from ``variables``.

    Raises ``InterpolationError`` naming the key path and variable when a
    reference is unresolved (fail closed). Non-string values pass through.
    """
    out: dict[str, Any] = {}
    for key in sorted(values):
        value = values[key]
        if isinstance(value, str):
            out[key] = _interpolate_text(key, value, variables)
        else:
            out[key] = value
    return out


def _interpolate_text(key: str, text: str, variables: Mapping[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in variables:
            raise InterpolationError(f"unresolved variable ${{{name}}} in {key}")
        return str(variables[name])

    return _VAR_PATTERN.sub(replace, text)
