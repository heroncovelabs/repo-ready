"""Deep-merge layered JSON config dicts with provenance and schema key checks.

Pure standard library.  :func:`merge_config_layers` merges :class:`ConfigLayer`
objects in the given order, from lowest to highest precedence:

- objects (mappings) merge recursively, key by key; merging an empty object
  into an existing object changes nothing;
- every other value (scalars, lists, ``None``) replaces what lower layers set,
  and so does an object replacing a non-object or the reverse;
- every leaf of the result records, in :attr:`MergeResult.provenance`, the name
  of the layer that set it.  Empty objects count as leaves.

An optional schema restricts the keys layers may set.  It is a nested mapping
of allowed keys: a mapping value lists the keys allowed inside that object,
``None`` allows any value.

Layer data must be JSON-compatible: non-empty string keys; ``None``, ``bool``,
``int``, finite ``float``, ``str``, lists (or tuples) and mappings as values;
nested at most :data:`MAX_DEPTH` levels deep.  Every violation raises
:class:`ConfigMergeError`.  Result keys and provenance are sorted, so the output
does not depend on the key order of the inputs.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "ConfigLayer",
    "ConfigMergeError",
    "MergeResult",
    "merge_config_layers",
]

#: Deepest allowed nesting of keys and list items, counted from the top level.
MAX_DEPTH = 64

Path = tuple[str, ...]
Schema = Mapping[str, "Schema | None"]


class ConfigMergeError(ValueError):
    """Raised when a layer, its data or the schema is malformed."""


def _dotted(path: Path) -> str:
    return ".".join(path) or "<root>"


def _check_depth(path: Path) -> None:
    if len(path) > MAX_DEPTH:
        raise ConfigMergeError(f"{_dotted(path)}: nested deeper than {MAX_DEPTH} levels")


def _check_key(key: object, path: Path) -> str:
    if not isinstance(key, str) or not key:
        raise ConfigMergeError(f"{_dotted(path)}: keys must be non-empty strings, got {key!r}")
    return key


def _normalize(value: object, path: Path) -> Any:
    """Return a plain deep copy of JSON-compatible ``value``."""
    _check_depth(path)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigMergeError(f"{_dotted(path)}: non-finite number {value!r}")
        return value
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            key = _check_key(key, path)
            result[key] = _normalize(item, (*path, key))
        return result
    if isinstance(value, (list, tuple)):
        return [_normalize(item, (*path, str(index))) for index, item in enumerate(value)]
    raise ConfigMergeError(f"{_dotted(path)}: unsupported value type {type(value).__name__}")


@dataclass(frozen=True)
class ConfigLayer:
    """A named config layer; ``data`` is validated and deep-copied on creation."""

    name: str
    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigMergeError(f"layer name must be a non-empty string, got {self.name!r}")
        name = self.name.strip()
        if not isinstance(self.data, Mapping):
            raise ConfigMergeError(
                f"layer {name!r}: data must be a mapping, got {type(self.data).__name__}"
            )
        try:
            data = _normalize(self.data, ())
        except ConfigMergeError as exc:
            raise ConfigMergeError(f"layer {name!r}: {exc}") from None
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "data", data)


@dataclass(frozen=True)
class MergeResult:
    """The merged config and, per leaf key path, the layer that set it."""

    config: dict[str, Any]
    provenance: dict[Path, str]

    def source_of(self, *path: str) -> str | None:
        """Return the layer that set the leaf at ``path``, or ``None``."""
        return self.provenance.get(path)


def _check_schema(schema: object, path: Path) -> None:
    _check_depth(path)
    if not isinstance(schema, Mapping):
        raise ConfigMergeError(f"schema {_dotted(path)}: must be a mapping or None")
    for key, sub in schema.items():
        key = _check_key(key, path)
        if sub is not None:
            _check_schema(sub, (*path, key))


def _validate_keys(data: dict[str, Any], schema: Schema, path: Path, layer: str) -> None:
    for key, value in data.items():
        key_path = (*path, key)
        if key not in schema:
            raise ConfigMergeError(f"layer {layer!r}: unknown key {_dotted(key_path)!r}")
        sub = schema[key]
        if sub is None:
            continue
        if not isinstance(value, dict):
            raise ConfigMergeError(f"layer {layer!r}: {_dotted(key_path)!r} must be an object")
        _validate_keys(value, sub, key_path, layer)


def _forget(provenance: dict[Path, str], path: Path) -> None:
    for recorded in [p for p in provenance if p[: len(path)] == path]:
        del provenance[recorded]


def _record(provenance: dict[Path, str], path: Path, value: Any, layer: str) -> None:
    if isinstance(value, dict) and value:
        for key, item in value.items():
            _record(provenance, (*path, key), item, layer)
    else:
        provenance[path] = layer


def _merge_into(
    target: dict[str, Any],
    source: dict[str, Any],
    prefix: Path,
    layer: str,
    provenance: dict[Path, str],
) -> None:
    for key, value in source.items():
        path = (*prefix, key)
        current = target.get(key)
        if isinstance(value, dict) and isinstance(current, dict):
            if value:
                # ``current`` may be an empty-object leaf that now gains children.
                provenance.pop(path, None)
            _merge_into(current, value, path, layer, provenance)
        else:
            _forget(provenance, path)
            target[key] = copy.deepcopy(value)
            _record(provenance, path, value, layer)


def _sorted(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _sorted(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sorted(item) for item in value]
    return value


def merge_config_layers(
    layers: Iterable[ConfigLayer], *, schema: Schema | None = None
) -> MergeResult:
    """Deep-merge ``layers``, later layers taking precedence over earlier ones.

    Raises :class:`ConfigMergeError` when ``layers`` is not an iterable of
    :class:`ConfigLayer`, two layers share a name, the schema is malformed, or
    a layer sets a key the schema does not allow.
    """
    if not isinstance(layers, Iterable) or isinstance(layers, (str, bytes, Mapping)):
        raise ConfigMergeError(f"layers must be an iterable of ConfigLayer, got {layers!r}")
    if schema is not None:
        _check_schema(schema, ())

    config: dict[str, Any] = {}
    provenance: dict[Path, str] = {}
    seen: set[str] = set()
    for layer in layers:
        if not isinstance(layer, ConfigLayer):
            raise ConfigMergeError(f"expected a ConfigLayer, got {type(layer).__name__}")
        if layer.name in seen:
            raise ConfigMergeError(f"duplicate layer name {layer.name!r}")
        seen.add(layer.name)
        if schema is not None:
            _validate_keys(layer.data, schema, (), layer.name)
        _merge_into(config, layer.data, (), layer.name, provenance)
    return MergeResult(config=_sorted(config), provenance=dict(sorted(provenance.items())))
