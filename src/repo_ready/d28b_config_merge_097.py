"""Deep-merge layered JSON configuration dicts with provenance tracking.

``merge_layers(layers)`` folds a sequence of :class:`ConfigLayer` objects into
one configuration dict, later layers overriding earlier ones:

- when both sides hold a mapping, the mappings are merged recursively;
- otherwise the later value replaces the earlier one outright (lists are
  replaced, never concatenated, and a scalar may replace a mapping or vice
  versa).

Every leaf of the merged result (a non-mapping value or an empty mapping) is
attributed to the layer that supplied it.  Provenance is keyed by dotted path
such as ``"db.host"``, so configuration keys must be non-empty strings without
``"."``.

Values must be JSON-compatible: ``None``, ``bool``, ``int``, finite ``float``,
``str``, ``list`` and string-keyed mappings.  Inputs are never mutated; the
merged config is built from fresh copies.

When ``schema_keys`` is given, every leaf path in every layer must either be a
schema key or lie beneath one (``"db"`` admits ``"db.host"``); otherwise
:class:`SchemaError` lists the unknown paths.

The result is deterministic: config keys keep first-appearance order across
layers and provenance is sorted by path.

Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ConfigLayer",
    "MergeResult",
    "SchemaError",
    "merge_layers",
]

_Path = tuple[str, ...]


class SchemaError(ValueError):
    """Raised when layers contain keys outside the allowed schema.

    ``unknown_keys`` holds the offending dotted paths, sorted and unique.
    """

    def __init__(self, unknown_keys: Iterable[str]) -> None:
        self.unknown_keys: tuple[str, ...] = tuple(sorted(set(unknown_keys)))
        super().__init__("unknown config keys: " + ", ".join(self.unknown_keys))


@dataclass(frozen=True)
class ConfigLayer:
    """One named configuration layer, e.g. ``defaults`` or ``user``."""

    name: str
    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("ConfigLayer name must be a string")
        if not self.name.strip():
            raise ValueError("ConfigLayer name must not be empty")
        if not isinstance(self.data, Mapping):
            raise TypeError(f"layer {self.name!r}: data must be a mapping")


@dataclass(frozen=True)
class MergeResult:
    """The merged config plus the layer name behind each leaf path."""

    config: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, str] = field(default_factory=dict)

    def source_of(self, path: str) -> str:
        """Return the layer that supplied the leaf at dotted ``path``.

        Raises :class:`KeyError` when ``path`` is not a leaf of the result.
        """
        try:
            return self.provenance[path]
        except KeyError:
            raise KeyError(f"no leaf config value at {path!r}") from None


def merge_layers(
    layers: Sequence[ConfigLayer],
    *,
    schema_keys: Iterable[str] | None = None,
) -> MergeResult:
    """Deep-merge ``layers`` in order, later layers taking precedence.

    Raises :class:`TypeError` for arguments or values of the wrong type,
    :class:`ValueError` for malformed keys, non-finite floats or duplicate
    layer names, and :class:`SchemaError` for keys outside ``schema_keys``.
    """
    checked_layers = _check_layers(layers)
    schema = None if schema_keys is None else _check_schema(schema_keys)

    config: dict[str, Any] = {}
    origins: dict[_Path, str] = {}
    unknown: list[str] = []
    for layer in checked_layers:
        _merge_into(config, layer.data, (), layer.name, origins, schema, unknown)
    if unknown:
        raise SchemaError(unknown)

    provenance = {
        ".".join(path): origins[path] for path in sorted(_leaf_paths(config, ()))
    }
    return MergeResult(config=config, provenance=provenance)


def _check_layers(layers: Sequence[ConfigLayer]) -> tuple[ConfigLayer, ...]:
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of ConfigLayer")
    seen: set[str] = set()
    for layer in layers:
        if not isinstance(layer, ConfigLayer):
            raise TypeError(
                f"layers must contain ConfigLayer, got {type(layer).__name__}"
            )
        if layer.name in seen:
            raise ValueError(f"duplicate layer name: {layer.name!r}")
        seen.add(layer.name)
    return tuple(layers)


def _check_schema(schema_keys: Iterable[str]) -> frozenset[_Path]:
    if isinstance(schema_keys, (str, bytes)):
        raise TypeError("schema_keys must be an iterable of strings, not a string")
    schema: set[_Path] = set()
    for key in schema_keys:
        if not isinstance(key, str):
            raise TypeError("schema keys must be strings")
        parts = tuple(key.split("."))
        if not all(parts):
            raise ValueError(f"malformed schema key: {key!r}")
        schema.add(parts)
    return frozenset(schema)


def _check_key(key: object, prefix: _Path, layer: str) -> str:
    where = ".".join(prefix) or "<root>"
    if not isinstance(key, str):
        raise TypeError(f"layer {layer!r}: non-string key {key!r} under {where}")
    if not key or "." in key:
        raise ValueError(f"layer {layer!r}: malformed key {key!r} under {where}")
    return key


def _merge_into(
    target: dict[str, Any],
    source: Mapping[Any, Any],
    prefix: _Path,
    layer: str,
    origins: dict[_Path, str],
    schema: frozenset[_Path] | None,
    unknown: list[str],
) -> None:
    for raw_key, value in source.items():
        path = prefix + (_check_key(raw_key, prefix, layer),)
        key = path[-1]
        if isinstance(value, Mapping):
            existing = target.get(key)
            if not isinstance(existing, dict):
                existing = target[key] = {}
                origins[path] = layer
            if not value:
                _check_leaf(path, schema, unknown)
            _merge_into(existing, value, path, layer, origins, schema, unknown)
        else:
            _check_leaf(path, schema, unknown)
            target[key] = _copy_value(value, path, layer)
            origins[path] = layer


def _check_leaf(
    path: _Path, schema: frozenset[_Path] | None, unknown: list[str]
) -> None:
    if schema is None:
        return
    if not any(path[:depth] in schema for depth in range(1, len(path) + 1)):
        unknown.append(".".join(path))


def _copy_value(value: Any, path: _Path, layer: str) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                f"layer {layer!r}: non-finite float at {'.'.join(path)}"
            )
        return value
    if isinstance(value, list):
        return [_copy_value(item, path, layer) for item in value]
    if isinstance(value, Mapping):
        return {
            _check_key(key, path, layer): _copy_value(item, path + (key,), layer)
            for key, item in value.items()
        }
    raise TypeError(
        f"layer {layer!r}: unsupported value of type {type(value).__name__}"
        f" at {'.'.join(path)}"
    )


def _leaf_paths(config: Mapping[str, Any], prefix: _Path) -> Iterable[_Path]:
    for key, value in config.items():
        path = prefix + (key,)
        if isinstance(value, dict) and value:
            yield from _leaf_paths(value, path)
        else:
            yield path
