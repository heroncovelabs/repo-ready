"""Multi-environment configuration inheritance resolver.

Layers are merged in the order base -> environment -> override with a deep
merge: nested mappings merge key by key, every other value (including lists)
is replaced wholesale by the later layer. Each leaf key records which layer
set it last, so provenance maps dotted key paths to layer names.

Inheritance is declared with an ``extends`` key inside a layer that names
other layers (a string or list of strings). Cycles in ``extends`` raise
``ConfigCycleError``. Unknown layer names raise ``ConfigResolveError``.

Schema validation supports the types ``str``, ``int``, ``float``, ``bool``,
``enum`` (a list of allowed values) and ``range`` (inclusive numeric bounds),
plus a ``required`` flag. Values of the form ``${VAR}`` in strings are
interpolated from the supplied environment mapping; unresolved variables fail
closed with ``ConfigInterpolationError``.

Errors raised by this module never embed host paths; they name layers and
dotted key paths only.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

EXTENDS_KEY = "extends"
BASE_LAYER = "base"
_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_TYPES = ("str", "int", "float", "bool", "enum", "range")


class ConfigResolveError(ValueError):
    """Raised for malformed layers, unknown layers or invalid schema rules."""


class ConfigCycleError(ConfigResolveError):
    """Raised when ``extends`` declarations form a cycle."""


class ConfigInterpolationError(ConfigResolveError):
    """Raised when a ``${VAR}`` reference cannot be resolved."""


class ConfigValidationError(ConfigResolveError):
    """Raised when resolved values violate the schema."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = tuple(errors)
        super().__init__("; ".join(self.errors))


@dataclass(frozen=True)
class ResolvedConfig:
    """Resolved values plus provenance: dotted key path -> layer name."""

    values: dict[str, Any]
    provenance: dict[str, str] = field(default_factory=dict)


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Return a new dict merging ``override`` onto ``base`` recursively."""
    merged: dict[str, Any] = {}
    for key, value in base.items():
        merged[key] = value
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _leaf_paths(data: Mapping[str, Any], prefix: str = "") -> list[str]:
    paths: list[str] = []
    for key, value in data.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            paths.extend(_leaf_paths(value, dotted + "."))
        else:
            paths.append(dotted)
    return paths


def _set_provenance(
    data: Mapping[str, Any], layer: str, provenance: dict[str, str], prefix: str = ""
) -> None:
    for key, value in data.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            _set_provenance(value, layer, provenance, dotted + ".")
        else:
            provenance[dotted] = layer


def _get_value(data: Mapping[str, Any], dotted: str) -> Any:
    node: Any = data
    for part in dotted.split("."):
        node = node[part]
    return node


def _extends_of(layer_name: str, layer: Mapping[str, Any]) -> tuple[str, ...]:
    if EXTENDS_KEY not in layer:
        return ()
    raw = layer[EXTENDS_KEY]
    if isinstance(raw, str):
        names: list[Any] = [raw]
    elif isinstance(raw, list):
        names = list(raw)
    else:
        raise ConfigResolveError(
            f"layer {layer_name!r}: '{EXTENDS_KEY}' must be a string or list of strings"
        )
    for name in names:
        if not isinstance(name, str) or not name:
            raise ConfigResolveError(
                f"layer {layer_name!r}: '{EXTENDS_KEY}' entries must be non-empty strings"
            )
    return tuple(names)


def resolve_layer(
    layers: Mapping[str, Mapping[str, Any]], name: str
) -> ResolvedConfig:
    """Resolve layer ``name`` by first merging its ``extends`` parents.

    Parents are merged in declaration order, then the layer itself on top.
    Detects cycles via a DFS stack and raises ``ConfigCycleError`` listing the
    cycle as ``a -> b -> a``.
    """
    if not isinstance(layers, Mapping):
        raise ConfigResolveError("layers must be a mapping of layer name to mapping")
    if name not in layers:
        raise ConfigResolveError(f"unknown layer {name!r}")

    provenance: dict[str, str] = {}

    def visit(layer_name: str, stack: list[str]) -> dict[str, Any]:
        if layer_name in stack:
            cycle = stack[stack.index(layer_name):] + [layer_name]
            raise ConfigCycleError("inheritance cycle: " + " -> ".join(cycle))
        if layer_name not in layers:
            raise ConfigResolveError(f"unknown layer {layer_name!r}")
        layer = layers[layer_name]
        if not isinstance(layer, Mapping):
            raise ConfigResolveError(f"layer {layer_name!r} must be a mapping")
        merged: dict[str, Any] = {}
        for parent in _extends_of(layer_name, layer):
            merged = deep_merge(merged, visit(parent, stack + [layer_name]))
        own = {k: v for k, v in layer.items() if k != EXTENDS_KEY}
        # Provenance is recorded by the layer that owns the leaf; later layers overwrite it.
        _set_provenance(own, layer_name, provenance)
        return deep_merge(merged, own)

    values = visit(name, [])
    # Drop provenance entries whose leaves were overwritten by a mapping layer.
    live = set(_leaf_paths(values))
    provenance = {k: v for k, v in provenance.items() if k in live}
    return ResolvedConfig(values=values, provenance=provenance)


def interpolate(value: Any, env: Mapping[str, str], path: str = "") -> Any:
    """Replace ``${VAR}`` references in strings (recursively in mappings/lists).

    Raises ``ConfigInterpolationError`` naming the dotted ``path`` and the
    missing variable names when any reference cannot be resolved.
    """
    if isinstance(value, Mapping):
        return {
            k: interpolate(v, env, f"{path}.{k}" if path else str(k)) for k, v in value.items()
        }
    if isinstance(value, list):
        return [interpolate(v, env, f"{path}[{i}]") for i, v in enumerate(value)]
    if not isinstance(value, str):
        return value
    missing = sorted({m for m in _VAR_PATTERN.findall(value) if m not in env})
    if missing:
        raise ConfigInterpolationError(
            f"unresolved variable(s) {', '.join(missing)} at {path or '<root>'}"
        )
    return _VAR_PATTERN.sub(lambda m: str(env[m.group(1)]), value)


def _type_error(path: str, rule: Mapping[str, Any], value: Any) -> str | None:
    kind = rule.get("type")
    if kind == "str":
        ok = isinstance(value, str)
    elif kind == "int":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif kind == "float":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    elif kind == "bool":
        ok = isinstance(value, bool)
    elif kind == "enum":
        return None if value in rule["values"] else (
            f"{path}: must be one of {list(rule['values'])!r}, not {value!r}"
        )
    elif kind == "range":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{path}: must be a number in [{rule['min']}, {rule['max']}]"
        return None if rule["min"] <= value <= rule["max"] else (
            f"{path}: {value!r} is outside [{rule['min']}, {rule['max']}]"
        )
    else:
        raise ConfigResolveError(f"schema for {path!r} has unknown type {kind!r}")
    return None if ok else f"{path}: expected {kind}, got {type(value).__name__}"


def validate_schema(
    values: Mapping[str, Any], schema: Mapping[str, Mapping[str, Any]]
) -> tuple[str, ...]:
    """Validate dotted-path ``schema`` rules against ``values``.

    Each rule is a mapping with ``type`` (one of str/int/float/bool/enum/range),
    optional ``required`` (bool), ``values`` for enum and ``min``/``max`` for
    range. Returns sorted error strings; raises ``ConfigValidationError`` if
    any exist. Returns ``()`` when valid.
    """
    errors: list[str] = []
    for path in sorted(schema):
        rule = schema[path]
        if not isinstance(rule, Mapping) or rule.get("type") not in _TYPES:
            raise ConfigResolveError(f"schema for {path!r} needs a type in {_TYPES}")
        if rule.get("type") == "enum" and not isinstance(rule.get("values"), (list, tuple)):
            raise ConfigResolveError(f"enum schema for {path!r} needs a 'values' list")
        if rule.get("type") == "range" and not all(
            isinstance(rule.get(b), (int, float)) and not isinstance(rule.get(b), bool)
            for b in ("min", "max")
        ):
            raise ConfigResolveError(f"range schema for {path!r} needs numeric 'min' and 'max'")
        try:
            value = _get_value(values, path)
        except (KeyError, TypeError):
            if rule.get("required", False):
                errors.append(f"{path}: required key is missing")
            continue
        error = _type_error(path, rule, value)
        if error:
            errors.append(error)
    if errors:
        raise ConfigValidationError(sorted(errors))
    return ()
