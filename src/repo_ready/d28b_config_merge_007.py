"""Deep-merge layered JSON configuration with provenance and schema checks.

Pure standard library.  :func:`merge_layers` takes an ordered sequence of
:class:`ConfigLayer` objects (lowest precedence first, e.g. defaults, then a
project file, then environment overrides) and folds them into one config:

- objects are merged recursively, key by key;
- any other value (scalars, ``null`` and arrays) replaces what an earlier
  layer set at the same path, and an object replacing a scalar (or the
  reverse) replaces it wholesale;
- every leaf is attributed to the layer that set it last, keyed by its dotted
  path (``"db.port"``).  Objects themselves are not attributed.

An optional *schema* restricts which keys may appear.  It is a nested mapping
whose values are either ``None`` (a leaf that accepts any JSON value) or a
mapping (a section that must be a JSON object whose keys are checked
recursively against it).

Inputs are validated strictly: keys must be non-empty strings without ``.``,
values must be JSON-compatible (finite numbers only), and layer names must be
unique.  Output objects and provenance are sorted by key so results are
deterministic regardless of input key order.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

__all__ = [
    "ConfigLayer",
    "MergeResult",
    "merge_layers",
    "parse_layer",
]

Schema = Mapping[str, "Schema | None"]


@dataclass(frozen=True)
class ConfigLayer:
    """One named configuration source, e.g. ``ConfigLayer("defaults", {...})``."""

    name: str
    data: Mapping[str, Any]


@dataclass(frozen=True)
class MergeResult:
    """The merged config plus which layer set each leaf (by dotted path)."""

    config: dict[str, Any]
    provenance: Mapping[str, str]

    def source_of(self, path: str) -> str:
        """Return the layer name that set the leaf at dotted *path*."""
        try:
            return self.provenance[path]
        except KeyError:
            raise KeyError(f"no leaf value at {path!r}") from None


def parse_layer(name: str, text: str) -> ConfigLayer:
    """Parse JSON *text* into a layer, rejecting duplicate keys and NaN/Infinity."""
    if not isinstance(text, str):
        raise TypeError(f"layer {name!r}: JSON text must be a str, got {type(text).__name__}")
    try:
        data = json.loads(text, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"layer {name!r}: invalid JSON: {exc}") from None
    except ValueError as exc:
        raise ValueError(f"layer {name!r}: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError(f"layer {name!r}: top-level JSON value must be an object")
    return ConfigLayer(name=name, data=data)


def merge_layers(layers: Sequence[ConfigLayer], *, schema: Schema | None = None) -> MergeResult:
    """Merge *layers* in order (later wins) and track where each leaf came from."""
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of ConfigLayer")
    if schema is not None:
        _check_schema(schema, "")

    config: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    seen: set[str] = set()
    for index, layer in enumerate(layers):
        if not isinstance(layer, ConfigLayer):
            raise TypeError(f"layers[{index}] must be a ConfigLayer, got {type(layer).__name__}")
        name = _check_name(layer.name, index)
        if name in seen:
            raise ValueError(f"duplicate layer name {name!r}")
        seen.add(name)
        data = _normalize_object(layer.data, name, "")
        if schema is not None:
            _validate_against_schema(data, schema, name, "")
        _merge_into(config, data, name, "", provenance)

    return MergeResult(
        config=_sorted_object(config),
        provenance=MappingProxyType(dict(sorted(provenance.items()))),
    )


def _merge_into(
    target: dict[str, Any], source: dict[str, Any], layer: str, prefix: str, provenance: dict[str, str]
) -> None:
    for key, value in source.items():
        path = f"{prefix}{key}"
        existing = target.get(key)
        if isinstance(value, dict) and isinstance(existing, dict):
            _merge_into(existing, value, layer, f"{path}.", provenance)
            continue
        if key in target:
            _drop_provenance(provenance, path)
        target[key] = value
        _record_leaves(value, layer, path, provenance)


def _record_leaves(value: Any, layer: str, path: str, provenance: dict[str, str]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _record_leaves(child, layer, f"{path}.{key}", provenance)
    else:
        provenance[path] = layer


def _drop_provenance(provenance: dict[str, str], path: str) -> None:
    nested = f"{path}."
    for key in [k for k in provenance if k == path or k.startswith(nested)]:
        del provenance[key]


def _check_name(name: object, index: int) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"layers[{index}] name must be a non-empty string")
    return name


def _check_key(key: object, layer: str, prefix: str) -> str:
    where = prefix.rstrip(".") or "<root>"
    if not isinstance(key, str):
        raise TypeError(f"layer {layer!r}: key {key!r} under {where} must be a str")
    if not key or "." in key:
        raise ValueError(f"layer {layer!r}: key {key!r} under {where} must be non-empty and contain no '.'")
    return key


def _normalize_object(data: object, layer: str, prefix: str) -> dict[str, Any]:
    if not isinstance(data, Mapping):
        where = prefix.rstrip(".") or "<root>"
        raise TypeError(f"layer {layer!r}: {where} must be a mapping, got {type(data).__name__}")
    return {
        _check_key(key, layer, prefix): _normalize_value(value, layer, f"{prefix}{key}")
        for key, value in data.items()
    }


def _normalize_value(value: object, layer: str, path: str) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"layer {layer!r}: {path} must be a finite number")
        return value
    if isinstance(value, Mapping):
        return _normalize_object(value, layer, f"{path}.")
    if isinstance(value, (list, tuple)):
        return [_normalize_value(item, layer, f"{path}[{i}]") for i, item in enumerate(value)]
    raise TypeError(f"layer {layer!r}: {path} has non-JSON type {type(value).__name__}")


def _check_schema(schema: object, prefix: str) -> None:
    if not isinstance(schema, Mapping):
        raise TypeError(f"schema at {prefix.rstrip('.') or '<root>'} must be a mapping")
    for key, sub in schema.items():
        if not isinstance(key, str) or not key or "." in key:
            raise ValueError(f"schema key {key!r} must be a non-empty string without '.'")
        if sub is not None:
            _check_schema(sub, f"{prefix}{key}.")


def _validate_against_schema(data: dict[str, Any], schema: Schema, layer: str, prefix: str) -> None:
    for key in sorted(data):
        path = f"{prefix}{key}"
        if key not in schema:
            raise ValueError(f"layer {layer!r}: unknown config key {path!r}")
        sub = schema[key]
        if sub is None:
            continue
        if not isinstance(data[key], dict):
            raise ValueError(f"layer {layer!r}: {path!r} must be an object")
        _validate_against_schema(data[key], sub, layer, f"{path}.")


def _sorted_object(value: dict[str, Any]) -> dict[str, Any]:
    return {key: _sorted_value(value[key]) for key in sorted(value)}


def _sorted_value(value: Any) -> Any:
    if isinstance(value, dict):
        return _sorted_object(value)
    if isinstance(value, list):
        return [_sorted_value(item) for item in value]
    return value


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _reject_constant(token: str) -> None:
    raise ValueError(f"non-finite number {token} is not allowed")
