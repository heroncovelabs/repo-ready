"""Deep-merge layered JSON-style config dicts with provenance and schema checks.

Pure standard library.  :func:`merge_configs` takes an ordered sequence of
layers (for example defaults, then a project file, then environment overrides)
and returns a :class:`MergeResult` holding:

- ``config``: the merged dict.  Mappings merge recursively, so later layers
  override individual leaves.  Any other value (scalar, list, ``None``) replaces
  what came before, and a mapping that replaces a scalar or list (or the other
  way round) drops the old value entirely.  Inputs are never mutated.
- ``provenance``: a dict from dotted leaf path (``"db.host"``) to the name of
  the layer that supplied the final value, sorted by path.

Keys are non-empty strings without ``"."`` or surrounding whitespace.  Values
must be JSON-compatible: ``None``, ``bool``, ``int``, finite ``float``, ``str``,
``list`` of such values, or ``dict`` with string keys.  Anything else is
rejected before merging, including values in layers that get overridden.

An optional *schema* maps dotted leaf paths to the expected type (or tuple of
types).  Every leaf of the merged config must be declared in the schema and
must match its type; ``bool`` only matches when ``bool`` is declared.  Empty
mappings hold no leaves and are not checked.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "ConfigMergeError",
    "ConfigSchemaError",
    "MergeResult",
    "merge_configs",
]

#: Maximum nesting depth of mappings and lists in any layer.
MAX_DEPTH = 64

_SEPARATOR = "."


class ConfigMergeError(ValueError):
    """A layer, key, value or layer name is malformed."""


class ConfigSchemaError(ConfigMergeError):
    """The merged config has an undeclared key or a value of the wrong type."""


@dataclass(frozen=True)
class MergeResult:
    """Merged config plus the layer that supplied each leaf."""

    config: dict[str, Any]
    provenance: dict[str, str] = field(default_factory=dict)


def _check_key(key: object, where: str) -> str:
    if not isinstance(key, str):
        raise ConfigMergeError(f"{where}: key must be a str, got {type(key).__name__}")
    if not key or key != key.strip() or _SEPARATOR in key:
        raise ConfigMergeError(f"{where}: invalid key {key!r}")
    return key


def _check_value(value: object, where: str, depth: int, active: set[int]) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigMergeError(f"{where}: float must be finite, got {value!r}")
        return
    if depth >= MAX_DEPTH:
        raise ConfigMergeError(f"{where}: nesting deeper than {MAX_DEPTH}")
    if isinstance(value, (Mapping, list)):
        if id(value) in active:
            raise ConfigMergeError(f"{where}: cyclic structure")
        active.add(id(value))
        try:
            if isinstance(value, list):
                for index, item in enumerate(value):
                    _check_value(item, f"{where}[{index}]", depth + 1, active)
            else:
                for key, item in value.items():
                    _check_key(key, where)
                    _check_value(item, f"{where}.{key}", depth + 1, active)
        finally:
            active.discard(id(value))
        return
    raise ConfigMergeError(f"{where}: unsupported value type {type(value).__name__}")


def _copy_value(value: Any) -> Any:
    if isinstance(value, list):
        return [_copy_value(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _copy_value(item) for key, item in value.items()}
    return value


def _drop_below(provenance: dict[str, str], path: str) -> None:
    prefix = path + _SEPARATOR
    for key in [k for k in provenance if k.startswith(prefix)]:
        del provenance[key]


def _merge_mapping(
    target: dict[str, Any],
    source: Mapping[str, Any],
    provenance: dict[str, str],
    prefix: str,
    layer: str,
) -> None:
    for key, value in source.items():
        path = prefix + key
        if isinstance(value, Mapping):
            existing = target.get(key)
            if not isinstance(existing, dict):
                _drop_below(provenance, path)
                provenance.pop(path, None)
                existing = {}
                target[key] = existing
            _merge_mapping(existing, value, provenance, path + _SEPARATOR, layer)
        else:
            _drop_below(provenance, path)
            provenance.pop(path, None)
            target[key] = _copy_value(value)
            provenance[path] = layer


def _walk_leaves(config: Mapping[str, Any], prefix: str = "") -> list[str]:
    leaves: list[str] = []
    for key, value in config.items():
        path = prefix + key
        if isinstance(value, Mapping):
            leaves.extend(_walk_leaves(value, path + _SEPARATOR))
        else:
            leaves.append(path)
    return leaves


def _check_schema(
    schema: Mapping[str, Any], config: Mapping[str, Any], provenance: Mapping[str, str]
) -> None:
    for path in _walk_leaves(config):
        if path not in schema:
            raise ConfigSchemaError(
                f"undeclared key {path!r} from layer {provenance[path]!r}"
            )
        expected = schema[path]
        value = _lookup(config, path)
        if isinstance(value, bool) and bool not in expected:
            ok = False
        else:
            ok = isinstance(value, expected)
        if not ok:
            raise ConfigSchemaError(
                f"{path!r} from layer {provenance[path]!r} has type "
                f"{type(value).__name__}, expected "
                + " or ".join(t.__name__ for t in expected)
            )


def _lookup(config: Mapping[str, Any], path: str) -> Any:
    node: Any = config
    for part in path.split(_SEPARATOR):
        node = node[part]
    return node


def _normalise_schema(schema: object) -> dict[str, tuple[type, ...]]:
    if not isinstance(schema, Mapping):
        raise TypeError(f"schema must be a Mapping, got {type(schema).__name__}")
    result: dict[str, tuple[type, ...]] = {}
    for path, spec in schema.items():
        if not isinstance(path, str) or not path:
            raise ConfigMergeError(f"schema: invalid path {path!r}")
        for part in path.split(_SEPARATOR):
            _check_key(part, f"schema {path!r}")
        types = spec if isinstance(spec, tuple) else (spec,)
        if not types or not all(isinstance(t, type) for t in types):
            raise ConfigMergeError(
                f"schema {path!r}: expected a type or a non-empty tuple of types"
            )
        result[path] = types
    return result


def _normalise_names(layers: Sequence[Any], layer_names: Sequence[str] | None) -> list[str]:
    if layer_names is None:
        return [f"layer-{index}" for index in range(len(layers))]
    if isinstance(layer_names, (str, bytes)) or not isinstance(layer_names, Sequence):
        raise TypeError("layer_names must be a sequence of str")
    if len(layer_names) != len(layers):
        raise ConfigMergeError(
            f"layer_names has {len(layer_names)} entries for {len(layers)} layers"
        )
    names: list[str] = []
    for name in layer_names:
        if not isinstance(name, str) or not name or name != name.strip():
            raise ConfigMergeError(f"invalid layer name {name!r}")
        names.append(name)
    if len(set(names)) != len(names):
        raise ConfigMergeError("layer names must be unique")
    return names


def merge_configs(
    layers: Sequence[Mapping[str, Any]],
    *,
    schema: Mapping[str, type | tuple[type, ...]] | None = None,
    layer_names: Sequence[str] | None = None,
) -> MergeResult:
    """Deep-merge *layers* in order; later layers win.

    Args:
        layers: Ordered mappings, lowest precedence first.  An empty sequence
            gives an empty config.
        schema: Optional mapping of dotted leaf path to expected type(s).  When
            given, undeclared leaves and wrong types raise
            :class:`ConfigSchemaError`.
        layer_names: Optional unique non-empty names, one per layer, used in
            provenance and errors.  Defaults to ``"layer-0"``, ``"layer-1"``, ...

    Raises:
        TypeError: an argument has the wrong container type.
        ConfigMergeError: a key, value, layer name or schema entry is malformed.
        ConfigSchemaError: the merged config fails the schema.
    """
    if isinstance(layers, (str, bytes, Mapping)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of mappings")
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a Mapping, got {type(layer).__name__}")
    names = _normalise_names(layers, layer_names)
    normalised = None if schema is None else _normalise_schema(schema)

    for name, layer in zip(names, layers):
        for key, value in layer.items():
            _check_key(key, f"layer {name!r}")
            _check_value(value, f"layer {name!r}: {key}", 1, set())

    config: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for name, layer in zip(names, layers):
        _merge_mapping(config, layer, provenance, "", name)

    if normalised is not None:
        _check_schema(normalised, config, provenance)

    return MergeResult(config=config, provenance=dict(sorted(provenance.items())))
