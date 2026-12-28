"""Deep-merge layered JSON config dicts with provenance and schema key checks.

Pure standard library.  :func:`merge_config_layers` applies a sequence of
:class:`ConfigLayer` objects in order, lowest precedence first:

- nested mappings are merged key by key, recursively;
- any other value (scalar, ``None`` or list) replaces what was there before,
  and so does a mapping that meets a non-mapping or vice versa;
- the result records, for the dotted path of every non-mapping value, the
  name of the layer that supplied it.

Layer data must be JSON-compatible: mappings with non-empty string keys that
contain no ``"."``, lists, strings, booleans, finite numbers and ``None``.
When ``schema_keys`` is given, every dotted path in every layer must be one of
those keys or a parent of one; anything else is rejected before merging.

Merged mappings and the provenance table are sorted by key, so the output is
deterministic and does not alias the input data.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ConfigLayer",
    "MergeResult",
    "merge_config_layers",
]

_SEPARATOR = "."


@dataclass(frozen=True)
class ConfigLayer:
    """One named config source; ``data`` is validated and deep-copied."""

    name: str
    data: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("layer name must be a non-empty string")
        if not isinstance(self.data, Mapping):
            raise TypeError(f"layer {self.name!r}: data must be a mapping, got {type(self.data).__name__}")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "data", _copy_mapping(self.data, self.name.strip(), ""))


@dataclass(frozen=True)
class MergeResult:
    """Merged config plus the layer name behind each dotted leaf path."""

    config: dict[str, Any]
    provenance: dict[str, str]


def merge_config_layers(
    layers: Iterable[ConfigLayer],
    *,
    schema_keys: Iterable[str] | None = None,
) -> MergeResult:
    """Merge ``layers`` in order, later layers overriding earlier ones."""
    layer_list = list(layers)
    names: set[str] = set()
    for layer in layer_list:
        if not isinstance(layer, ConfigLayer):
            raise TypeError(f"layers must be ConfigLayer instances, got {type(layer).__name__}")
        if layer.name in names:
            raise ValueError(f"duplicate layer name {layer.name!r}")
        names.add(layer.name)

    if schema_keys is not None:
        allowed = _allowed_paths(schema_keys)
        for layer in layer_list:
            _check_schema(layer.data, allowed, layer.name, "")

    config: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer in layer_list:
        _merge_into(config, layer.data, provenance, layer.name, "")
    return MergeResult(config=_sorted(config), provenance=dict(sorted(provenance.items())))


def _join(prefix: str, key: str) -> str:
    return f"{prefix}{_SEPARATOR}{key}" if prefix else key


def _copy_mapping(data: Mapping[Any, Any], layer: str, path: str) -> dict[str, Any]:
    copied: dict[str, Any] = {}
    for key, value in data.items():
        if not isinstance(key, str):
            raise TypeError(f"layer {layer!r}: key {key!r} under {path or '<root>'!r} must be a string")
        if not key or _SEPARATOR in key:
            raise ValueError(f"layer {layer!r}: key {key!r} under {path or '<root>'!r} must be non-empty without '.'")
        copied[key] = _copy_value(value, layer, _join(path, key))
    return copied


def _copy_value(value: Any, layer: str, path: str) -> Any:
    if isinstance(value, Mapping):
        return _copy_mapping(value, layer, path)
    if isinstance(value, list):
        return [_copy_value(item, layer, f"{path}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"layer {layer!r}: {path!r} must be a finite number")
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"layer {layer!r}: {path!r} has non-JSON value of type {type(value).__name__}")


def _allowed_paths(schema_keys: Iterable[str]) -> frozenset[str]:
    if isinstance(schema_keys, str):
        raise TypeError("schema_keys must be an iterable of dotted paths, not a string")
    allowed: set[str] = set()
    for key in schema_keys:
        if not isinstance(key, str):
            raise TypeError(f"schema key {key!r} must be a string")
        parts = key.split(_SEPARATOR)
        if not all(parts):
            raise ValueError(f"schema key {key!r} must be a non-empty dotted path")
        for end in range(1, len(parts) + 1):
            allowed.add(_SEPARATOR.join(parts[:end]))
    return frozenset(allowed)


def _check_schema(data: Mapping[str, Any], allowed: frozenset[str], layer: str, prefix: str) -> None:
    for key in sorted(data):
        path = _join(prefix, key)
        if path not in allowed:
            raise ValueError(f"layer {layer!r}: unknown config key {path!r}")
        value = data[key]
        if isinstance(value, Mapping):
            _check_schema(value, allowed, layer, path)


def _drop_subtree(provenance: dict[str, str], path: str) -> None:
    nested = path + _SEPARATOR
    for key in [k for k in provenance if k == path or k.startswith(nested)]:
        del provenance[key]


def _merge_into(
    target: dict[str, Any],
    source: Mapping[str, Any],
    provenance: dict[str, str],
    layer: str,
    prefix: str,
) -> None:
    for key, value in source.items():
        path = _join(prefix, key)
        if isinstance(value, dict):
            if not isinstance(target.get(key), dict):
                _drop_subtree(provenance, path)
                target[key] = {}
            _merge_into(target[key], value, provenance, layer, path)
        else:
            _drop_subtree(provenance, path)
            target[key] = value
            provenance[path] = layer


def _sorted(value: Any) -> Any:
    """Return a key-sorted deep copy so results never alias layer data."""
    if isinstance(value, dict):
        return {key: _sorted(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sorted(item) for item in value]
    return value
