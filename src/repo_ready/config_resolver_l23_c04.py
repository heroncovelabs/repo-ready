"""Multi-environment configuration inheritance resolver.

Layers are merged in the order ``base -> environment -> override``. Mappings
are deep-merged, every other value replaces the value below it. Each leaf key
of the result records which layer set it (provenance, a dotted key path mapped
to the layer name).

Inheritance between environments is declared with an ``extends`` key inside a
layer (a string naming another environment). Cycles are rejected.

Schema validation supports the types ``str``, ``int``, ``float``, ``bool``,
``enum`` and ``range`` plus a ``required`` flag. Values may contain
``${VAR}`` references which are interpolated from a mapping of variables; an
unresolved reference is a fail-closed error.

Errors are raised as ``ConfigResolutionError`` with a clear message.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

BASE = "base"
OVERRIDE = "override"
EXTENDS_KEY = "extends"

_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_TYPES = ("str", "int", "float", "bool", "enum", "range")


class ConfigResolutionError(ValueError):
    """Raised for cycles, unknown environments, bad schemas or interpolation."""


@dataclass(frozen=True)
class ResolvedConfig:
    """Result of resolving one environment.

    ``values`` is the merged nested dict, ``provenance`` maps each dotted leaf
    path to the layer name that set it, and ``chain`` lists the environments
    applied in order (base first).
    """

    environment: str
    values: dict[str, Any]
    provenance: dict[str, str]
    chain: tuple[str, ...]


@dataclass(frozen=True)
class FieldSchema:
    """Typed schema for one dotted key path."""

    type: str
    required: bool = False
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in _TYPES:
            raise ConfigResolutionError(f"unknown schema type {self.type!r}")
        if self.type == "enum" and not self.choices:
            raise ConfigResolutionError("enum schema needs non-empty choices")
        if self.type == "range":
            if self.minimum is None or self.maximum is None:
                raise ConfigResolutionError("range schema needs minimum and maximum")
            if self.minimum > self.maximum:
                raise ConfigResolutionError("range minimum must not exceed maximum")


def deep_merge(base: Mapping[str, Any], upper: Mapping[str, Any]) -> dict[str, Any]:
    """Return a new dict where mappings merge recursively and ``upper`` wins."""
    result: dict[str, Any] = {key: _copy(value) for key, value in base.items()}
    for key, value in upper.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = _copy(value)
    return result


def _copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy(item) for item in value]
    return value


def _leaf_paths(data: Mapping[str, Any], prefix: str = "") -> list[str]:
    paths: list[str] = []
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping) and value:
            paths.extend(_leaf_paths(value, path))
        else:
            paths.append(path)
    return sorted(paths)


def _set_path(data: dict[str, Any], path: str, value: Any) -> None:
    *parents, leaf = path.split(".")
    node = data
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = value


def _get_path(data: Mapping[str, Any], path: str) -> Any:
    node: Any = data
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return _MISSING
        node = node[part]
    return node


_MISSING = object()


def resolve_environment(
    environments: Mapping[str, Mapping[str, Any]],
    name: str,
    base: str = BASE,
    override: Mapping[str, Any] | None = None,
) -> ResolvedConfig:
    """Resolve ``name`` by following ``extends`` links up to the base layer.

    The chain is ``base`` (the ``base`` environment, when present), then the
    ``extends`` ancestors from the root down to ``name``, then ``override``
    (an optional final layer). Provenance records the layer for every leaf.
    """
    if not isinstance(name, str) or not name:
        raise ConfigResolutionError("environment name must be a non-empty string")
    chain_names = _inheritance_chain(environments, name)
    layers: list[tuple[str, Mapping[str, Any]]] = []
    if base in environments and base not in chain_names:
        layers.append((base, _strip_extends(environments[base])))
    for env_name in chain_names:
        layers.append((env_name, _strip_extends(environments[env_name])))
    if override is not None:
        layers.append((OVERRIDE, override))

    merged: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer_name, layer in layers:
        merged = deep_merge(merged, layer)
        for path in _leaf_paths(layer):
            provenance[path] = layer_name
    # Drop provenance entries for paths that were overwritten by a mapping
    # layer (only leaves of the final values are reported).
    final_paths = set(_leaf_paths(merged))
    provenance = {path: provenance[path] for path in final_paths if path in provenance}
    return ResolvedConfig(
        environment=name,
        values=merged,
        provenance=dict(sorted(provenance.items())),
        chain=tuple([base] if base in environments and base not in chain_names else [])
        + tuple(chain_names)
        + ((OVERRIDE,) if override is not None else ()),
    )


def _strip_extends(layer: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in layer.items() if key != EXTENDS_KEY}


def _inheritance_chain(environments: Mapping[str, Mapping[str, Any]], name: str) -> list[str]:
    """Return the ancestor chain of ``name`` ordered root first."""
    chain: list[str] = []
    seen: list[str] = []
    current: str | None = name
    while current is not None:
        if current in seen:
            cycle = " -> ".join(seen[seen.index(current):] + [current])
            raise ConfigResolutionError(f"inheritance cycle detected: {cycle}")
        if current not in environments:
            raise ConfigResolutionError(f"unknown environment {current!r}")
        seen.append(current)
        chain.append(current)
        parent = environments[current].get(EXTENDS_KEY)
        if parent is not None and (not isinstance(parent, str) or not parent):
            raise ConfigResolutionError(
                f"'{EXTENDS_KEY}' of environment {current!r} must be a non-empty string"
            )
        current = parent
    return list(reversed(chain))


def interpolate(value: Any, variables: Mapping[str, str]) -> Any:
    """Replace ``${VAR}`` references in strings, recursively in containers.

    Unresolved references raise ``ConfigResolutionError`` (fail-closed).
    """
    if isinstance(value, str):
        def replace(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in variables:
                raise ConfigResolutionError(f"unresolved variable ${{{key}}}")
            return str(variables[key])

        return _VAR_PATTERN.sub(replace, value)
    if isinstance(value, Mapping):
        return {key: interpolate(item, variables) for key, item in value.items()}
    if isinstance(value, list):
        return [interpolate(item, variables) for item in value]
    return value


def validate_schema(
    values: Mapping[str, Any], schema: Mapping[str, FieldSchema]
) -> list[str]:
    """Return sorted error strings ``"<path>: <problem>"`` for ``values``.

    Required schema paths that are missing are reported. Present values are
    checked against their declared type, choices or range. Paths that have no
    schema entry are not reported here (see the linter for unused keys).
    """
    errors: list[str] = []
    for path, spec in schema.items():
        value = _get_path(values, path)
        if value is _MISSING:
            if spec.required:
                errors.append(f"{path}: required key is missing")
            continue
        problem = _check_value(value, spec)
        if problem:
            errors.append(f"{path}: {problem}")
    return sorted(errors)


def _check_value(value: Any, spec: FieldSchema) -> str | None:
    # bool is a subclass of int: reject it for int/float/range explicitly.
    if spec.type == "str":
        return None if isinstance(value, str) else f"expected str, got {_name(value)}"
    if spec.type == "bool":
        return None if isinstance(value, bool) else f"expected bool, got {_name(value)}"
    if spec.type == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            return f"expected int, got {_name(value)}"
        return None
    if spec.type == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"expected float, got {_name(value)}"
        return None
    if spec.type == "enum":
        if value not in spec.choices:
            return f"must be one of {list(spec.choices)!r}, got {value!r}"
        return None
    # range
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"expected number in range, got {_name(value)}"
    if value < spec.minimum or value > spec.maximum:
        return f"{value!r} outside range [{spec.minimum}, {spec.maximum}]"
    return None


def _name(value: Any) -> str:
    return type(value).__name__
