"""Deep-merge layered JSON configuration dicts with provenance tracking.

Layers are applied in order, so later layers take precedence. Nested objects
merge key by key; any other value (scalars, lists, ``null``) replaces what was
there before. An empty object merged onto an existing object changes nothing.

The result records, for every leaf as a dotted path, the name of the layer
that supplied it. Keys must be non-empty strings without ``.`` so dotted paths
stay unambiguous. An optional schema of allowed dotted paths rejects unknown
keys; a schema path also allows everything beneath it.

All output is deterministic: objects are rebuilt with sorted keys and the
provenance mapping is sorted by path. Inputs are never mutated.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SEPARATOR = "."


class ConfigMergeError(ValueError):
    """Raised for malformed layers, values, schemas or unknown keys."""


@dataclass(frozen=True)
class ConfigLayer:
    """One named configuration layer holding a JSON object."""

    name: str
    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigMergeError("layer name must be a non-empty string")
        if not isinstance(self.data, Mapping):
            raise ConfigMergeError(f"layer {self.name!r} data must be a JSON object")
        _validate_value(self.data, self.name, "")
        # Snapshot the data so later caller mutations cannot bypass validation.
        object.__setattr__(self, "data", _copy(self.data))

    @classmethod
    def from_json(cls, name: str, text: str) -> ConfigLayer:
        """Build a layer from JSON text that must decode to an object."""
        if not isinstance(text, str):
            raise ConfigMergeError(f"layer {name!r} JSON text must be a string")
        try:
            data = json.loads(text)
        except ValueError as error:
            raise ConfigMergeError(f"layer {name!r} is not valid JSON: {error.msg}") from None
        return cls(name, data)


@dataclass(frozen=True)
class MergeResult:
    """Merged configuration plus the layer that supplied each leaf path."""

    config: dict[str, Any]
    provenance: dict[str, str]

    def source_of(self, path: str) -> str:
        """Return the layer name that supplied the leaf at ``path``."""
        try:
            return self.provenance[path]
        except KeyError:
            raise ConfigMergeError(f"no leaf value at path {path!r}") from None


def merge_layers(
    layers: Sequence[ConfigLayer],
    allowed_keys: Iterable[str] | None = None,
) -> MergeResult:
    """Deep-merge ``layers`` in order and return config with provenance.

    When ``allowed_keys`` is given, every leaf path in every layer must equal,
    lie beneath, or be an ancestor of one of the allowed dotted paths.
    """
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise ConfigMergeError("layers must be a sequence of ConfigLayer")
    seen: set[str] = set()
    for layer in layers:
        if not isinstance(layer, ConfigLayer):
            raise ConfigMergeError("layers must be a sequence of ConfigLayer")
        if layer.name in seen:
            raise ConfigMergeError(f"duplicate layer name {layer.name!r}")
        seen.add(layer.name)

    schema = None if allowed_keys is None else _parse_schema(allowed_keys)
    merged: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer in layers:
        if schema is not None:
            unknown = unknown_keys(layer.data, schema)
            if unknown:
                raise ConfigMergeError(
                    f"layer {layer.name!r} has unknown keys: {', '.join(unknown)}"
                )
        _merge_into(merged, layer.data, layer.name, "", provenance)

    return MergeResult(
        config=_sorted_copy(merged),
        provenance=dict(sorted(provenance.items())),
    )


def unknown_keys(data: Mapping[str, Any], allowed_keys: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted leaf paths of ``data`` not covered by ``allowed_keys``."""
    if not isinstance(data, Mapping):
        raise ConfigMergeError("data must be a JSON object")
    schema = _parse_schema(allowed_keys)
    return tuple(path for path in _leaf_paths(data, "") if not _is_allowed(path, schema))


def _parse_schema(allowed_keys: Iterable[str]) -> frozenset[str]:
    if isinstance(allowed_keys, (str, bytes)) or not isinstance(allowed_keys, Iterable):
        raise ConfigMergeError("allowed_keys must be an iterable of dotted paths")
    schema = set()
    for path in allowed_keys:
        if not isinstance(path, str) or not all(path.split(SEPARATOR)):
            raise ConfigMergeError(f"invalid schema path {path!r}")
        schema.add(path)
    return frozenset(schema)


def _is_allowed(path: str, schema: frozenset[str]) -> bool:
    for allowed in schema:
        if path == allowed or path.startswith(allowed + SEPARATOR):
            return True
        if allowed.startswith(path + SEPARATOR):
            return True
    return False


def _leaf_paths(data: Mapping[str, Any], prefix: str) -> list[str]:
    paths: list[str] = []
    for key in sorted(data):
        path = _join(prefix, key)
        value = data[key]
        if isinstance(value, Mapping) and value:
            paths.extend(_leaf_paths(value, path))
        else:
            paths.append(path)
    return paths


def _merge_into(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    prefix: str,
    provenance: dict[str, str],
) -> None:
    for key in sorted(source):
        path = _join(prefix, key)
        value = source[key]
        existing = target.get(key)
        if isinstance(value, Mapping) and isinstance(existing, dict):
            if value:
                provenance.pop(path, None)
                _merge_into(existing, value, layer, path, provenance)
            continue
        _drop_subtree(provenance, path)
        target[key] = _copy(value)
        _record(provenance, path, value, layer)


def _record(provenance: dict[str, str], path: str, value: Any, layer: str) -> None:
    if isinstance(value, Mapping) and value:
        for key in value:
            _record(provenance, _join(path, key), value[key], layer)
    else:
        provenance[path] = layer


def _drop_subtree(provenance: dict[str, str], path: str) -> None:
    nested = path + SEPARATOR
    for existing in [p for p in provenance if p == path or p.startswith(nested)]:
        del provenance[existing]


def _validate_value(value: Any, layer: str, path: str) -> None:
    where = f"layer {layer!r} at {path or '<root>'!r}"
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigMergeError(f"{where}: non-finite number is not valid JSON")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_value(item, layer, f"{path}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str) or not key or SEPARATOR in key:
                raise ConfigMergeError(
                    f"{where}: key {key!r} must be a non-empty string without {SEPARATOR!r}"
                )
            _validate_value(item, layer, _join(path, key))
        return
    raise ConfigMergeError(f"{where}: unsupported type {type(value).__name__}")


def _copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _copy(value[key]) for key in value}
    if isinstance(value, list):
        return [_copy(item) for item in value]
    return value


def _sorted_copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _sorted_copy(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sorted_copy(item) for item in value]
    return value


def _join(prefix: str, key: str) -> str:
    return f"{prefix}{SEPARATOR}{key}" if prefix else key
