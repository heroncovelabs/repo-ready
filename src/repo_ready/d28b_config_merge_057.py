"""Deep-merge layered JSON-like configuration with provenance and schema checks.

Layers are applied in the order given; a later layer overrides an earlier one.
Mappings merge recursively; every other value (including lists) replaces the
previous value as a whole. Provenance maps each leaf path (dotted, for example
``"server.port"``) to the name of the layer that supplied its final value.

Output keys are sorted at every level, so results are deterministic. Only
JSON-compatible data is accepted: mappings with non-empty string keys that do
not contain ``"."``, lists, strings, booleans, integers, finite floats and
``None``. Every error subclasses ``ConfigMergeError``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ConfigLayer",
    "ConfigMergeError",
    "LayerError",
    "MergedConfig",
    "SchemaError",
    "merge_layers",
    "validate_schema",
]

SEPARATOR = "."
MAX_DEPTH = 64


class ConfigMergeError(ValueError):
    """Base class for every error raised by this module."""


class LayerError(ConfigMergeError):
    """A layer has an invalid name, invalid data or is duplicated."""


class SchemaError(ConfigMergeError):
    """The schema is malformed or merged values do not match it."""


@dataclass(frozen=True)
class ConfigLayer:
    """One named configuration layer (for example a parsed JSON file)."""

    name: str
    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise LayerError("layer name must be a non-empty string")
        if not isinstance(self.data, Mapping):
            raise LayerError(f"layer {self.name!r}: data must be a mapping")
        _check_value(self.data, self.name, ())


@dataclass(frozen=True)
class MergedConfig:
    """Result of merging layers.

    ``values`` is the merged tree with sorted keys. ``provenance`` maps each
    leaf dotted path to the layer that set it, sorted by path. ``layers`` lists
    the layer names in the order they were applied.
    """

    values: Mapping[str, Any]
    provenance: Mapping[str, str]
    layers: tuple[str, ...]


def merge_layers(
    layers: Iterable[ConfigLayer],
    schema: Mapping[str, Any] | None = None,
) -> MergedConfig:
    """Deep-merge ``layers`` in order and optionally validate against ``schema``.

    The input data is copied, so the caller's objects are never aliased by the
    result. Raises ``LayerError`` for malformed or duplicate layers and
    ``SchemaError`` when the merged result does not satisfy ``schema``.
    """
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    names: list[str] = []
    for layer in layers:
        if not isinstance(layer, ConfigLayer):
            raise LayerError(f"expected ConfigLayer, got {type(layer).__name__}")
        if layer.name in names:
            raise LayerError(f"duplicate layer name {layer.name!r}")
        _check_value(layer.data, layer.name, ())
        names.append(layer.name)
        _merge_into(values, layer.data, layer.name, (), provenance)

    result = _sort_tree(values)
    if schema is not None:
        validate_schema(result, schema)
    return MergedConfig(
        values=result,
        provenance=dict(sorted(provenance.items())),
        layers=tuple(names),
    )


def validate_schema(values: Mapping[str, Any], schema: Mapping[str, Any]) -> None:
    """Check that ``values`` only uses keys in ``schema`` and has the right types.

    A schema entry is either a type, a tuple of types, or a nested mapping
    describing a nested object. Keys missing from ``values`` are allowed.
    Unknown keys, wrong types and malformed schema entries raise
    ``SchemaError``. Booleans never satisfy an ``int``-only entry.
    """
    if not isinstance(schema, Mapping):
        raise SchemaError("schema must be a mapping")
    _check_spec_tree(schema, ())
    if not isinstance(values, Mapping):
        raise SchemaError("values must be a mapping")
    _validate_node(values, schema, ())


def _check_value(value: Any, layer: str, path: tuple[str, ...], depth: int = 0) -> None:
    where = SEPARATOR.join(path) or "<root>"
    if depth > MAX_DEPTH:
        raise LayerError(f"layer {layer!r}: nesting deeper than {MAX_DEPTH} at {where}")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LayerError(f"layer {layer!r}: non-finite number at {where}")
        return
    if isinstance(value, list):
        for item in value:
            _check_value(item, layer, path, depth + 1)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str) or not key or SEPARATOR in key:
                raise LayerError(f"layer {layer!r}: invalid key {key!r} at {where}")
            _check_value(item, layer, path + (key,), depth + 1)
        return
    raise LayerError(
        f"layer {layer!r}: unsupported value of type {type(value).__name__} at {where}"
    )


def _forget(provenance: dict[str, str], dotted: str) -> None:
    """Remove provenance for ``dotted`` and everything beneath it."""
    prefix = dotted + SEPARATOR
    for key in list(provenance):
        if key == dotted or key.startswith(prefix):
            del provenance[key]


def _merge_into(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    prefix: tuple[str, ...],
    provenance: dict[str, str],
) -> None:
    for key, value in source.items():
        path = prefix + (key,)
        dotted = SEPARATOR.join(path)
        if isinstance(value, Mapping):
            existing = target.get(key)
            if not isinstance(existing, dict):
                _forget(provenance, dotted)
                existing = target[key] = {}
                if not value:
                    provenance[dotted] = layer
            _merge_into(existing, value, layer, path, provenance)
        else:
            _forget(provenance, dotted)
            target[key] = copy.deepcopy(value)
            provenance[dotted] = layer


def _sort_tree(node: Any) -> Any:
    if isinstance(node, dict):
        return {key: _sort_tree(node[key]) for key in sorted(node)}
    return node


def _type_names(types: tuple[type, ...]) -> str:
    return " or ".join(t.__name__ for t in types)


def _check_spec_tree(schema: Mapping[str, Any], path: tuple[str, ...]) -> None:
    for key, spec in schema.items():
        if not isinstance(key, str) or not key:
            raise SchemaError(f"schema key {key!r} must be a non-empty string")
        dotted = SEPARATOR.join(path + (key,))
        if isinstance(spec, Mapping):
            _check_spec_tree(spec, path + (key,))
        elif isinstance(spec, type):
            continue
        elif (
            isinstance(spec, tuple)
            and spec
            and all(isinstance(item, type) for item in spec)
        ):
            continue
        else:
            raise SchemaError(f"invalid schema entry for {dotted!r}")


def _matches(value: Any, types: tuple[type, ...]) -> bool:
    if isinstance(value, bool) and bool not in types:
        return False
    return isinstance(value, types)


def _validate_node(node: Mapping[str, Any], schema: Mapping[str, Any], path: tuple[str, ...]) -> None:
    for key in sorted(node, key=str):
        dotted = SEPARATOR.join(path + (str(key),))
        if key not in schema:
            raise SchemaError(f"unknown key {dotted!r}")
        spec = schema[key]
        value = node[key]
        if isinstance(spec, Mapping):
            if not isinstance(value, Mapping):
                raise SchemaError(f"{dotted!r} must be an object")
            _validate_node(value, spec, path + (key,))
            continue
        types = (spec,) if isinstance(spec, type) else spec
        if not _matches(value, types):
            raise SchemaError(
                f"{dotted!r} must be {_type_names(types)}, got {type(value).__name__}"
            )
