"""Deep-merge layered JSON config dicts with provenance tracking.

Pure standard library.  :func:`merge_layers` takes an ordered sequence of
:class:`ConfigLayer` objects (lowest precedence first, e.g. defaults, then a
project file, then environment overrides) and merges them:

- nested objects are merged key by key, recursively;
- any other value (scalar, list, ``null``) replaces what earlier layers set,
  and lists are replaced wholesale rather than concatenated;
- an object replaces an earlier non-object value, and vice versa.

The result records, for every leaf, the name of the layer that supplied it,
keyed by its dotted path (``"server.port"``).  An empty object counts as a
leaf until a later layer puts keys into it.

An optional ``schema`` restricts which keys may appear: it is a nested mapping
in which a mapping value describes a nested section and any other value marks
a leaf that accepts any JSON value.  Unknown keys, or a non-object where the
schema expects a section, raise :class:`ConfigMergeError`.

All layers are validated before anything is merged, so a failure never yields
a partial result.  Keys keep the order in which they first appear across the
layers, and provenance is sorted by path, so output is deterministic.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ConfigLayer",
    "ConfigMergeError",
    "MergeResult",
    "layer_from_json",
    "merge_layers",
]

_Path = tuple[str, ...]


class ConfigMergeError(ValueError):
    """Raised for malformed layers, invalid values or keys outside the schema."""


@dataclass(frozen=True)
class ConfigLayer:
    """One named source of configuration, such as ``defaults`` or ``env``."""

    name: str
    data: Mapping[str, Any]


@dataclass(frozen=True)
class MergeResult:
    """The merged config and the layer that supplied each leaf path."""

    config: dict[str, Any]
    provenance: dict[str, str] = field(default_factory=dict)

    def source_of(self, path: str) -> str:
        """Return the layer name that supplied the leaf at dotted ``path``."""
        try:
            return self.provenance[path]
        except KeyError:
            raise KeyError(f"no leaf at path {path!r}") from None


def layer_from_json(name: str, text: str) -> ConfigLayer:
    """Parse ``text`` as a JSON object into a :class:`ConfigLayer`.

    Duplicate keys and the non-standard ``NaN``/``Infinity`` literals are
    rejected rather than silently accepted.
    """
    if not isinstance(text, str):
        raise ConfigMergeError(f"layer {name!r}: JSON text must be a string")
    try:
        data = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except ValueError as exc:
        raise ConfigMergeError(f"layer {name!r}: invalid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise ConfigMergeError(f"layer {name!r}: top-level JSON value must be an object")
    return ConfigLayer(name=name, data=data)


def merge_layers(
    layers: Sequence[ConfigLayer],
    *,
    schema: Mapping[str, Any] | None = None,
) -> MergeResult:
    """Merge ``layers`` in order, later layers taking precedence.

    An empty sequence yields an empty config.  Raises
    :class:`ConfigMergeError` if a layer is malformed, layer names are not
    unique, or (when ``schema`` is given) a layer uses a key it does not allow.
    """
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise ConfigMergeError("layers must be a sequence of ConfigLayer")
    if schema is not None:
        _validate_schema(schema, ())

    seen: set[str] = set()
    for index, layer in enumerate(layers):
        if not isinstance(layer, ConfigLayer):
            raise ConfigMergeError(f"layers[{index}] is not a ConfigLayer")
        if not isinstance(layer.name, str) or not layer.name.strip():
            raise ConfigMergeError(f"layers[{index}] must have a non-empty string name")
        if layer.name in seen:
            raise ConfigMergeError(f"duplicate layer name {layer.name!r}")
        seen.add(layer.name)
        _validate_section(layer.data, (), layer.name, schema)

    config: dict[str, Any] = {}
    provenance: dict[_Path, str] = {}
    for layer in layers:
        _merge_into(config, layer.data, (), layer.name, provenance)

    return MergeResult(
        config=config,
        provenance={_dotted(path): provenance[path] for path in sorted(provenance)},
    )


def _merge_into(
    target: dict[str, Any],
    source: Mapping[str, Any],
    prefix: _Path,
    layer: str,
    provenance: dict[_Path, str],
) -> None:
    for key, value in source.items():
        path = (*prefix, key)
        if isinstance(value, Mapping):
            existing = target.get(key)
            if not isinstance(existing, dict):
                _drop_subtree(provenance, path)
                existing = target[key] = {}
            if value:
                provenance.pop(path, None)
                _merge_into(existing, value, path, layer, provenance)
            elif not existing:
                provenance[path] = layer
        else:
            _drop_subtree(provenance, path)
            target[key] = copy.deepcopy(value)
            provenance[path] = layer


def _drop_subtree(provenance: dict[_Path, str], path: _Path) -> None:
    for recorded in [p for p in provenance if p[: len(path)] == path]:
        del provenance[recorded]


def _validate_section(
    data: object,
    path: _Path,
    layer: str,
    schema: Mapping[str, Any] | None,
) -> None:
    where = _dotted(path) or "<root>"
    if not isinstance(data, Mapping):
        raise ConfigMergeError(f"layer {layer!r}: {where} must be an object")
    for key, value in data.items():
        if not isinstance(key, str) or not key:
            raise ConfigMergeError(f"layer {layer!r}: {where} has a non-string or empty key {key!r}")
        if "." in key:
            raise ConfigMergeError(f"layer {layer!r}: key {key!r} in {where} must not contain '.'")
        child = (*path, key)
        if schema is None:
            child_schema = None
        elif key not in schema:
            raise ConfigMergeError(f"layer {layer!r}: unknown key {_dotted(child)!r}")
        else:
            child_schema = schema[key]
            if not isinstance(child_schema, Mapping):
                # Schema leaf: any JSON value is accepted below this point.
                _validate_value(value, child, layer)
                continue
        if isinstance(value, Mapping) or child_schema is not None:
            _validate_section(value, child, layer, child_schema)
        else:
            _validate_value(value, child, layer)


def _validate_value(value: object, path: _Path, layer: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigMergeError(f"layer {layer!r}: {_dotted(path)} is not a finite number")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_value(item, (*path[:-1], f"{path[-1]}[{index}]"), layer)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ConfigMergeError(f"layer {layer!r}: {_dotted(path)} has a non-string key {key!r}")
            _validate_value(item, (*path, key), layer)
        return
    raise ConfigMergeError(
        f"layer {layer!r}: {_dotted(path)} has non-JSON type {type(value).__name__}"
    )


def _validate_schema(schema: object, path: _Path) -> None:
    if not isinstance(schema, Mapping):
        raise ConfigMergeError("schema must be a mapping")
    for key, value in schema.items():
        if not isinstance(key, str) or not key or "." in key:
            where = _dotted(path) or "<root>"
            raise ConfigMergeError(f"schema key {key!r} in {where} must be a non-empty string without '.'")
        if isinstance(value, Mapping):
            _validate_schema(value, (*path, key))


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _reject_constant(name: str) -> None:
    raise ValueError(f"non-standard constant {name}")


def _dotted(path: _Path) -> str:
    return ".".join(path)
