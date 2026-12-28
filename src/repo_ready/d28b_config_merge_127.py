"""Deep-merge layered JSON config dicts with provenance and schema key checks.

Pure standard library.  :func:`merge_config_layers` applies
:class:`ConfigLayer` objects in order, so later layers override earlier ones:

- nested mappings are merged key by key, recursively;
- any other value (scalar, list, or a mapping replacing a non-mapping) replaces
  the earlier value wholesale, dropping the provenance of what it replaced;
- an empty mapping merged onto an existing mapping changes nothing.

Every leaf (a non-mapping value or an empty mapping) is attributed to the
layer that last set it, keyed by its dotted path such as ``"db.port"``.

Values must be JSON compatible: ``None``, ``bool``, ``int``, finite
``float``, ``str``, ``list`` and mappings with non-empty string keys that
contain no ``"."``.  When a ``schema`` of dotted paths is given, every key
must either be listed, lie under a listed path, or be an ancestor of one.

The merged config and the provenance are returned with keys sorted, so the
output does not depend on the key order of the inputs.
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
    "MergeResult",
    "merge_config_layers",
]


class ConfigMergeError(ValueError):
    """Raised for malformed layers, values or schema paths."""


@dataclass(frozen=True)
class ConfigLayer:
    """One named config source; ``values`` is validated and copied on creation."""

    name: str
    values: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigMergeError("layer name must be a non-empty string")
        if not isinstance(self.values, Mapping):
            raise ConfigMergeError(f"layer {self.name!r}: values must be a mapping")
        _validate_value(self.values, path="", layer=self.name)
        object.__setattr__(self, "values", copy.deepcopy(dict(self.values)))


@dataclass(frozen=True)
class MergeResult:
    """The merged config and the layer name that set each leaf path."""

    config: dict[str, Any]
    provenance: dict[str, str]


def merge_config_layers(
    layers: Iterable[ConfigLayer],
    *,
    schema: Iterable[str] | None = None,
) -> MergeResult:
    """Merge ``layers`` in order, later layers winning, and track provenance."""
    allowed = None if schema is None else _parse_schema(schema)
    config: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    seen_names: set[str] = set()
    for layer in layers:
        if not isinstance(layer, ConfigLayer):
            raise ConfigMergeError(f"expected ConfigLayer, got {type(layer).__name__}")
        if layer.name in seen_names:
            raise ConfigMergeError(f"duplicate layer name {layer.name!r}")
        seen_names.add(layer.name)
        if allowed is not None:
            _check_schema(layer.values, prefix=(), allowed=allowed, layer=layer.name)
        _merge_into(config, layer.values, prefix="", provenance=provenance, layer=layer.name)
    return MergeResult(
        config=_sorted_tree(config),
        provenance=dict(sorted(provenance.items())),
    )


def _validate_value(value: Any, *, path: str, layer: str) -> None:
    where = path or "<root>"
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigMergeError(f"layer {layer!r}: non-finite number at {where}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_value(item, path=f"{where}[{index}]", layer=layer)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str) or not key or "." in key:
                raise ConfigMergeError(
                    f"layer {layer!r}: invalid key {key!r} at {where}; "
                    "keys must be non-empty strings without '.'"
                )
            _validate_value(item, path=_join(path, key), layer=layer)
        return
    raise ConfigMergeError(
        f"layer {layer!r}: unsupported value of type {type(value).__name__} at {where}"
    )


def _parse_schema(schema: Iterable[str]) -> frozenset[tuple[str, ...]]:
    if isinstance(schema, str):
        raise ConfigMergeError("schema must be an iterable of dotted paths, not a string")
    paths = set()
    for entry in schema:
        if not isinstance(entry, str):
            raise ConfigMergeError(f"schema path must be a string, got {entry!r}")
        parts = tuple(entry.split("."))
        if not all(parts):
            raise ConfigMergeError(f"malformed schema path {entry!r}")
        paths.add(parts)
    return frozenset(paths)


def _check_schema(
    values: Mapping[str, Any],
    *,
    prefix: tuple[str, ...],
    allowed: frozenset[tuple[str, ...]],
    layer: str,
) -> None:
    for key in sorted(values):
        path = (*prefix, key)
        if any(path[:depth] in allowed for depth in range(1, len(path) + 1)):
            continue
        if not any(entry[: len(path)] == path for entry in allowed):
            raise ConfigMergeError(f"layer {layer!r}: unknown config key {'.'.join(path)!r}")
        value = values[key]
        if isinstance(value, Mapping):
            _check_schema(value, prefix=path, allowed=allowed, layer=layer)


def _merge_into(
    target: dict[str, Any],
    source: Mapping[str, Any],
    *,
    prefix: str,
    provenance: dict[str, str],
    layer: str,
) -> None:
    for key, value in source.items():
        path = _join(prefix, key)
        current = target.get(key)
        if isinstance(value, Mapping) and isinstance(current, dict):
            if value:
                # A once-empty mapping stops being a leaf when it gains keys.
                provenance.pop(path, None)
            _merge_into(current, value, prefix=path, provenance=provenance, layer=layer)
            continue
        _drop_provenance(provenance, path)
        if isinstance(value, Mapping):
            target[key] = {}
            if value:
                _merge_into(target[key], value, prefix=path, provenance=provenance, layer=layer)
            else:
                provenance[path] = layer
        else:
            target[key] = copy.deepcopy(value)
            provenance[path] = layer


def _drop_provenance(provenance: dict[str, str], path: str) -> None:
    nested = path + "."
    for recorded in [p for p in provenance if p == path or p.startswith(nested)]:
        del provenance[recorded]


def _sorted_tree(value: dict[str, Any]) -> dict[str, Any]:
    return {
        key: _sorted_tree(item) if isinstance(item, dict) else item
        for key, item in sorted(value.items())
    }


def _join(prefix: str, key: str) -> str:
    return f"{prefix}.{key}" if prefix else key
