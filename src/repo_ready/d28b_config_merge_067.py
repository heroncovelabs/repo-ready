"""Deep-merge layered JSON config dicts with provenance and schema key checks.

Pure standard library.  :func:`merge_config_layers` takes an ordered sequence
of :class:`ConfigLayer` objects, lowest precedence first (for example
``defaults``, ``project``, ``user``), and folds them into one config:

- nested objects (dicts) are merged key by key, recursively;
- every other value (scalars and lists) is replaced by the later layer;
- a dict replacing a non-dict, or the reverse, replaces it wholesale;
- an empty dict merged onto an existing dict leaves it unchanged.

The result records, for every leaf, the name of the layer that set it.  Leaf
paths are dotted (``"server.port"``), so config keys must be non-empty
strings without dots.  Empty objects count as leaves.

An optional ``schema`` restricts the allowed keys.  It is a nested mapping in
which a mapping value describes a section with its own allowed keys and any
other value (conventionally ``None``) marks a leaf that accepts any JSON
value.  Unknown keys, and non-object values for a section, raise
:class:`ValueError` naming the layer and the dotted path.

Values must be JSON compatible: ``None``, ``bool``, ``int``, finite
``float``, ``str``, lists of those, and dicts with string keys.  Inputs are
never mutated, and the merged config and provenance are key-sorted so the
output is deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ConfigLayer",
    "MergeResult",
    "merge_config_layers",
]


@dataclass(frozen=True)
class ConfigLayer:
    """One named layer of config values."""

    name: str
    values: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"layer name must be a str, got {type(self.name).__name__}")
        if not self.name.strip():
            raise ValueError("layer name must be a non-empty string")
        if not isinstance(self.values, Mapping):
            raise TypeError(
                f"layer {self.name!r} values must be a mapping, got {type(self.values).__name__}"
            )


@dataclass(frozen=True)
class MergeResult:
    """The merged config and the layer that set each dotted leaf path."""

    config: dict[str, Any]
    provenance: dict[str, str]

    def source_of(self, path: str) -> str:
        """Return the layer name that set ``path``; raise ``KeyError`` if unset."""
        return self.provenance[path]


def merge_config_layers(
    layers: Sequence[ConfigLayer],
    *,
    schema: Mapping[str, Any] | None = None,
) -> MergeResult:
    """Deep-merge ``layers`` in order, later layers taking precedence."""
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of ConfigLayer")
    if schema is not None:
        _validate_schema(schema, "")

    seen: set[str] = set()
    config: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer in layers:
        if not isinstance(layer, ConfigLayer):
            raise TypeError(f"expected ConfigLayer, got {type(layer).__name__}")
        if layer.name in seen:
            raise ValueError(f"duplicate layer name {layer.name!r}")
        seen.add(layer.name)
        _validate_object(layer.values, "", layer.name, schema)
        _merge_into(config, layer.values, "", layer.name, provenance)

    return MergeResult(
        config=_sorted_copy(config),
        provenance=dict(sorted(provenance.items())),
    )


def _join(prefix: str, key: str) -> str:
    return f"{prefix}.{key}" if prefix else key


def _validate_schema(schema: Any, prefix: str) -> None:
    if not isinstance(schema, Mapping):
        raise TypeError(f"schema at {prefix or '<root>'!r} must be a mapping")
    for key, sub in schema.items():
        _validate_key(key, prefix, "schema")
        if isinstance(sub, Mapping):
            _validate_schema(sub, _join(prefix, key))


def _validate_key(key: Any, prefix: str, where: str) -> None:
    if not isinstance(key, str):
        raise TypeError(f"{where}: key under {prefix or '<root>'!r} must be a str, got {key!r}")
    if not key or "." in key:
        raise ValueError(f"{where}: invalid key {_join(prefix, key)!r}; keys must be non-empty without '.'")


def _validate_object(
    values: Mapping[str, Any], prefix: str, layer: str, schema: Mapping[str, Any] | None
) -> None:
    for key, value in values.items():
        _validate_key(key, prefix, f"layer {layer!r}")
        path = _join(prefix, key)
        sub_schema = None
        if schema is not None:
            if key not in schema:
                raise ValueError(f"layer {layer!r}: unknown config key {path!r}")
            sub_schema = schema[key]
            if isinstance(sub_schema, Mapping) and not isinstance(value, Mapping):
                raise ValueError(f"layer {layer!r}: {path!r} must be an object")
            if not isinstance(sub_schema, Mapping):
                sub_schema = None
        if isinstance(value, Mapping):
            _validate_object(value, path, layer, sub_schema)
        else:
            _validate_value(value, path, layer)


def _validate_value(value: Any, path: str, layer: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"layer {layer!r}: {path!r} must be a finite number")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            item_path = f"{path}[{index}]"
            if isinstance(item, Mapping):
                _validate_object(item, item_path, layer, None)
            else:
                _validate_value(item, item_path, layer)
        return
    raise TypeError(f"layer {layer!r}: {path!r} has non-JSON value of type {type(value).__name__}")


def _drop_subtree(provenance: dict[str, str], path: str) -> None:
    prefix = path + "."
    for key in [k for k in provenance if k == path or k.startswith(prefix)]:
        del provenance[key]


def _merge_into(
    target: dict[str, Any],
    values: Mapping[str, Any],
    prefix: str,
    layer: str,
    provenance: dict[str, str],
) -> None:
    for key, value in values.items():
        path = _join(prefix, key)
        existing = target.get(key)
        if isinstance(value, Mapping):
            if not isinstance(existing, dict):
                _drop_subtree(provenance, path)
                existing = target[key] = {}
            _merge_into(existing, value, path, layer, provenance)
            if existing:
                provenance.pop(path, None)
            else:
                provenance[path] = layer
        else:
            _drop_subtree(provenance, path)
            target[key] = _sorted_copy(value)
            provenance[path] = layer


def _sorted_copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _sorted_copy(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sorted_copy(item) for item in value]
    return value
