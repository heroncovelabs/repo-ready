"""Deep-merge layered JSON config dicts with provenance tracking (variant d28b-157).

Layers are applied in order; later layers override earlier ones. Nested
objects are merged key by key, while every other value (including lists)
replaces the previous value wholesale. Each leaf in the merged result is
attributed to the layer that last set it, keyed by its dotted path.

An optional schema of allowed dotted paths restricts which keys may appear:
a leaf path is accepted when it, or one of its ancestors, is in the schema.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = ["ConfigLayer", "ConfigMergeError", "MergeResult", "merge_layers"]

_SEPARATOR = "."


class ConfigMergeError(ValueError):
    """Raised when layers, values or schema keys are invalid."""


@dataclass(frozen=True)
class ConfigLayer:
    """A named configuration layer holding a JSON object."""

    name: str
    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigMergeError("layer name must be a non-empty string")
        if not isinstance(self.data, Mapping):
            raise ConfigMergeError(
                f"layer {self.name!r}: data must be a mapping, "
                f"got {type(self.data).__name__}"
            )
        _validate_object(self.data, self.name, ())


@dataclass(frozen=True)
class MergeResult:
    """Merged config plus the layer name that supplied each leaf path."""

    config: dict[str, Any]
    provenance: dict[str, str] = field(default_factory=dict)


def merge_layers(
    layers: Sequence[ConfigLayer],
    *,
    allowed_keys: Iterable[str] | None = None,
) -> MergeResult:
    """Merge ``layers`` in order and return the result with provenance.

    Keys in the returned config and provenance are sorted for deterministic
    output. Raises :class:`ConfigMergeError` on invalid input or when a leaf
    path is not covered by ``allowed_keys``.
    """
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise ConfigMergeError("layers must be a sequence of ConfigLayer")
    seen: set[str] = set()
    for layer in layers:
        if not isinstance(layer, ConfigLayer):
            raise ConfigMergeError(
                f"expected ConfigLayer, got {type(layer).__name__}"
            )
        if layer.name in seen:
            raise ConfigMergeError(f"duplicate layer name {layer.name!r}")
        seen.add(layer.name)
    schema = None if allowed_keys is None else _validate_schema(allowed_keys)

    merged: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer in layers:
        _merge_into(merged, layer.data, layer.name, (), provenance)

    if schema is not None:
        for path in provenance:
            if not _is_allowed(path, schema):
                raise ConfigMergeError(f"key {path!r} is not allowed by schema")

    return MergeResult(
        config=_sorted_copy(merged),
        provenance=dict(sorted(provenance.items())),
    )


def _merge_into(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    prefix: tuple[str, ...],
    provenance: dict[str, str],
) -> None:
    for key, value in source.items():
        path = prefix + (key,)
        dotted = _join(path)
        if isinstance(value, Mapping):
            if not isinstance(target.get(key), dict):
                _drop_provenance(provenance, dotted)
                target[key] = {}
                if not value:
                    # An empty object is a leaf in its own right.
                    provenance[dotted] = layer
            elif value:
                # A previously empty object is now a branch, not a leaf.
                provenance.pop(dotted, None)
            _merge_into(target[key], value, layer, path, provenance)
        else:
            _drop_provenance(provenance, dotted)
            target[key] = _sorted_copy(value)
            provenance[dotted] = layer


def _drop_provenance(provenance: dict[str, str], path: str) -> None:
    nested = path + _SEPARATOR
    for existing in [p for p in provenance if p == path or p.startswith(nested)]:
        del provenance[existing]


def _validate_object(
    obj: Mapping[Any, Any], layer: str, prefix: tuple[str, ...]
) -> None:
    for key, value in obj.items():
        if not isinstance(key, str) or not key:
            raise ConfigMergeError(
                f"layer {layer!r}: keys must be non-empty strings, "
                f"got {key!r} at {_where(prefix)}"
            )
        if _SEPARATOR in key:
            raise ConfigMergeError(
                f"layer {layer!r}: key {key!r} at {_where(prefix)} "
                f"must not contain {_SEPARATOR!r}"
            )
        _validate_value(value, layer, prefix + (key,))


def _validate_value(value: Any, layer: str, path: tuple[str, ...]) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigMergeError(
                f"layer {layer!r}: non-finite number at {_where(path)}"
            )
        return
    if isinstance(value, Mapping):
        _validate_object(value, layer, path)
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_value(item, layer, path + (f"[{index}]",))
        return
    raise ConfigMergeError(
        f"layer {layer!r}: unsupported value type {type(value).__name__} "
        f"at {_where(path)}"
    )


def _validate_schema(allowed_keys: Iterable[str]) -> frozenset[str]:
    if isinstance(allowed_keys, (str, bytes)):
        raise ConfigMergeError("allowed_keys must be an iterable of paths")
    schema: set[str] = set()
    for path in allowed_keys:
        if not isinstance(path, str) or not path:
            raise ConfigMergeError(f"invalid schema path {path!r}")
        if any(not part for part in path.split(_SEPARATOR)):
            raise ConfigMergeError(f"schema path {path!r} has an empty segment")
        schema.add(path)
    return frozenset(schema)


def _is_allowed(path: str, schema: frozenset[str]) -> bool:
    parts = path.split(_SEPARATOR)
    return any(
        _SEPARATOR.join(parts[:end]) in schema for end in range(1, len(parts) + 1)
    )


def _sorted_copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _sorted_copy(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sorted_copy(item) for item in value]
    return value


def _join(path: tuple[str, ...]) -> str:
    return _SEPARATOR.join(path)


def _where(path: tuple[str, ...]) -> str:
    return _join(path) or "<root>"
