"""Deep-merge layered JSON config dicts with provenance and schema key checks.

Layers are applied in order; later layers win. Two JSON objects at the same
path are merged recursively, while any other value (scalars, lists, ``null``)
replaces whatever an earlier layer set there. Every leaf of the merged config
(a non-object value or an empty object) is attributed to the layer that last
set it, keyed by its dotted path such as ``"server.port"``.

When a schema is given, it is an iterable of dotted key paths. A path in the
merged config is permitted when it, or one of its ancestors, is in the schema,
or when it is an object that is an ancestor of a schema path.

All validation failures raise :class:`ConfigMergeError`. Inputs are never
mutated, and results are deep copies with keys sorted at every level.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

PATH_SEPARATOR = "."

_Path = tuple[str, ...]


class ConfigMergeError(ValueError):
    """Raised when layers, layer data or the schema are malformed."""


@dataclass(frozen=True)
class ConfigLayer:
    """One named config source, e.g. ``defaults`` or ``user``."""

    name: str
    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigMergeError("layer name must be a non-empty string")
        if not isinstance(self.data, Mapping):
            raise ConfigMergeError(f"layer {self.name!r}: data must be a JSON object")
        _validate_object(self.data, (), self.name)


@dataclass(frozen=True)
class MergeResult:
    """Merged config plus the layer name that set each dotted leaf path."""

    config: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, str] = field(default_factory=dict)

    def source_of(self, path: str) -> str:
        """Return the layer that set the leaf at dotted ``path``."""
        try:
            return self.provenance[path]
        except KeyError:
            raise KeyError(f"no leaf at path {path!r}") from None


def merge_layers(
    layers: Sequence[ConfigLayer],
    *,
    schema: Iterable[str] | None = None,
) -> MergeResult:
    """Merge ``layers`` in order and optionally validate keys against ``schema``.

    An empty sequence yields an empty config. Layer names must be unique.
    """
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise ConfigMergeError("layers must be a sequence of ConfigLayer")
    seen: set[str] = set()
    for layer in layers:
        if not isinstance(layer, ConfigLayer):
            raise ConfigMergeError(f"expected ConfigLayer, got {type(layer).__name__}")
        if layer.name in seen:
            raise ConfigMergeError(f"duplicate layer name {layer.name!r}")
        seen.add(layer.name)
    schema_paths = None if schema is None else _parse_schema(schema)

    merged: dict[str, Any] = {}
    provenance: dict[_Path, str] = {}
    for layer in layers:
        _merge_into(merged, layer.data, (), layer.name, provenance)

    if schema_paths is not None:
        unknown = sorted(
            _join(path) for path in provenance if not _permitted(path, schema_paths)
        )
        if unknown:
            raise ConfigMergeError(f"unknown config keys: {', '.join(unknown)}")

    return MergeResult(
        config=_sorted_copy(merged),
        provenance={_join(path): provenance[path] for path in sorted(provenance)},
    )


def _merge_into(
    target: dict[str, Any],
    source: Mapping[str, Any],
    prefix: _Path,
    layer_name: str,
    provenance: dict[_Path, str],
) -> None:
    for key, value in source.items():
        path = prefix + (key,)
        existing = target.get(key)
        if isinstance(existing, dict) and isinstance(value, Mapping):
            if value:
                # A filled object is no longer an empty-object leaf.
                provenance.pop(path, None)
                _merge_into(existing, value, path, layer_name, provenance)
            continue
        for old in [p for p in provenance if p[: len(path)] == path]:
            del provenance[old]
        target[key] = _plain_copy(value)
        for leaf in _leaf_paths(value, path):
            provenance[leaf] = layer_name


def _leaf_paths(value: Any, path: _Path) -> list[_Path]:
    if isinstance(value, Mapping) and value:
        leaves: list[_Path] = []
        for key, child in value.items():
            leaves.extend(_leaf_paths(child, path + (key,)))
        return leaves
    return [path]


def _permitted(path: _Path, schema_paths: frozenset[_Path]) -> bool:
    if any(path[:depth] in schema_paths for depth in range(1, len(path) + 1)):
        return True
    # An empty object leaf may stand in for a declared subtree.
    return any(allowed[: len(path)] == path for allowed in schema_paths)


def _parse_schema(schema: Iterable[str]) -> frozenset[_Path]:
    if isinstance(schema, (str, bytes)) or not isinstance(schema, Iterable):
        raise ConfigMergeError("schema must be an iterable of dotted key paths")
    paths: set[_Path] = set()
    for entry in schema:
        if not isinstance(entry, str):
            raise ConfigMergeError(f"schema entry must be a string, got {type(entry).__name__}")
        parts = tuple(entry.split(PATH_SEPARATOR))
        if not all(parts):
            raise ConfigMergeError(f"malformed schema path {entry!r}")
        paths.add(parts)
    return frozenset(paths)


def _validate_object(data: Mapping[Any, Any], path: _Path, layer_name: str) -> None:
    for key, value in data.items():
        if not isinstance(key, str):
            raise ConfigMergeError(
                f"layer {layer_name!r}: key {key!r} at {_where(path)} must be a string"
            )
        if not key or PATH_SEPARATOR in key:
            raise ConfigMergeError(
                f"layer {layer_name!r}: key {key!r} at {_where(path)} must be non-empty "
                f"and must not contain {PATH_SEPARATOR!r}"
            )
        _validate_value(value, path + (key,), layer_name)


def _validate_value(value: Any, path: _Path, layer_name: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigMergeError(f"layer {layer_name!r}: non-finite number at {_where(path)}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_value(item, path + (f"[{index}]",), layer_name)
        return
    if isinstance(value, Mapping):
        _validate_object(value, path, layer_name)
        return
    raise ConfigMergeError(
        f"layer {layer_name!r}: unsupported value type {type(value).__name__} at {_where(path)}"
    )


def _plain_copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_copy(child) for key, child in value.items()}
    return copy.deepcopy(value)


def _sorted_copy(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _sorted_copy(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sorted_copy(item) for item in value]
    return value


def _join(path: _Path) -> str:
    return PATH_SEPARATOR.join(path)


def _where(path: _Path) -> str:
    return repr(_join(path)) if path else "top level"
