"""Deep-merge layered JSON config dicts with provenance and schema key checks.

Layers are applied in order, so later layers override earlier ones.  Nested
objects are merged key by key (an empty object merged onto an object changes
nothing); every other value (scalars, ``null`` and lists) replaces the earlier
value wholesale, and an object replacing a non-object (or the reverse) replaces
it too.

Every leaf of the merged result is recorded in a provenance map from its dotted
path (``"server.port"``) to the name of the layer that supplied it.  Empty
objects count as leaves.  Because paths are dotted, keys must be non-empty and
must not contain ``"."``.

An optional schema of allowed dotted paths rejects unknown keys.  A path is
allowed when it is listed, lies below a listed path (the listed value is then
treated as opaque), or is an ancestor of a listed path.

Inputs are never mutated, the merged result has its keys sorted at every level,
and the provenance map is sorted by path, so identical input always yields
identical output.  Only the standard library is used.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ConfigLayer",
    "ConfigMergeError",
    "MergeResult",
    "merge_layers",
    "validate_keys",
]

PATH_SEPARATOR = "."


class ConfigMergeError(ValueError):
    """Raised for malformed layers, schemas or keys rejected by a schema."""


@dataclass(frozen=True)
class ConfigLayer:
    """A named config layer holding a JSON object."""

    name: str
    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigMergeError("layer name must be a non-empty string")
        if not isinstance(self.data, Mapping):
            raise ConfigMergeError(f"layer {self.name!r}: data must be a JSON object")
        object.__setattr__(self, "data", _plain_object(self.data, prefix="", layer=self.name))


@dataclass(frozen=True)
class MergeResult:
    """The merged config and the layer name behind each leaf path."""

    config: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, str] = field(default_factory=dict)


def merge_layers(
    layers: Sequence[ConfigLayer],
    *,
    allowed_keys: Iterable[str] | None = None,
) -> MergeResult:
    """Merge ``layers`` in order and return the result with its provenance.

    When ``allowed_keys`` is given, every layer is checked against it first and
    a :class:`ConfigMergeError` lists any unknown paths.  Layer names must be
    unique.  An empty sequence yields an empty result.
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

    if allowed_keys is not None:
        schema = _normalize_schema(allowed_keys)
        for layer in layers:
            _raise_unknown(layer.name, _unknown_paths(layer.data, schema))

    config: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer in layers:
        _merge_into(config, layer.data, prefix="", layer=layer.name, provenance=provenance)
    return MergeResult(
        config=_sorted_copy(config),
        provenance=dict(sorted(provenance.items())),
    )


def validate_keys(data: Mapping[str, Any], allowed_keys: Iterable[str]) -> list[str]:
    """Return the sorted dotted paths in ``data`` that ``allowed_keys`` rejects."""
    if not isinstance(data, Mapping):
        raise ConfigMergeError("data must be a JSON object")
    plain = _plain_object(data, prefix="", layer=None)
    return _unknown_paths(plain, _normalize_schema(allowed_keys))


def _plain_object(
    data: Mapping[Any, Any], *, prefix: str, layer: str | None, in_list: bool = False
) -> dict[str, Any]:
    """Validate a JSON object and return it as a plain ``dict`` copy.

    Objects nested in lists are opaque values never addressed by dotted
    paths, so there (``in_list``) keys only need to be strings.
    """
    where = prefix or "<root>"
    plain: dict[str, Any] = {}
    for key, value in data.items():
        if not isinstance(key, str):
            raise _error(layer, f"{where}: keys must be strings, got {type(key).__name__}")
        if not in_list and (not key or PATH_SEPARATOR in key):
            raise _error(layer, f"{where}: invalid key {key!r} (empty or contains '.')")
        plain[key] = _plain_value(value, path=_join(prefix, key), layer=layer, in_list=in_list)
    return plain


def _plain_value(value: Any, *, path: str, layer: str | None, in_list: bool) -> Any:
    if isinstance(value, Mapping):
        return _plain_object(value, prefix=path, layer=layer, in_list=in_list)
    if isinstance(value, list):
        return [
            _plain_value(item, path=f"{path}[{index}]", layer=layer, in_list=True)
            for index, item in enumerate(value)
        ]
    if isinstance(value, float) and not math.isfinite(value):
        raise _error(layer, f"{path}: non-finite number is not valid JSON")
    if value is not None and not isinstance(value, (bool, int, float, str)):
        raise _error(layer, f"{path}: unsupported value type {type(value).__name__}")
    return value


def _normalize_schema(allowed_keys: Iterable[str]) -> frozenset[str]:
    if isinstance(allowed_keys, (str, bytes)) or not isinstance(allowed_keys, Iterable):
        raise ConfigMergeError("allowed_keys must be an iterable of dotted paths")
    paths: set[str] = set()
    for path in allowed_keys:
        if not isinstance(path, str) or not all(path.split(PATH_SEPARATOR)):
            raise ConfigMergeError(f"invalid schema path {path!r}")
        paths.add(path)
    return frozenset(paths)


def _unknown_paths(data: Mapping[str, Any], schema: frozenset[str]) -> list[str]:
    ancestors = {
        PATH_SEPARATOR.join(parts[:end])
        for parts in (path.split(PATH_SEPARATOR) for path in schema)
        for end in range(1, len(parts))
    }
    unknown: list[str] = []

    def walk(node: Mapping[str, Any], prefix: str) -> None:
        for key, value in node.items():
            path = _join(prefix, key)
            if path in schema:
                continue
            if path in ancestors and isinstance(value, Mapping):
                walk(value, path)
            elif path not in ancestors:
                unknown.append(path)
            # An ancestor path holding a non-object is accepted as is: the
            # merge treats it as a leaf and later layers may still replace it.

    walk(data, "")
    return sorted(unknown)


def _raise_unknown(layer: str, unknown: list[str]) -> None:
    if unknown:
        raise ConfigMergeError(f"layer {layer!r}: unknown keys: {', '.join(unknown)}")


def _merge_into(
    target: dict[str, Any],
    source: Mapping[str, Any],
    *,
    prefix: str,
    layer: str,
    provenance: dict[str, str],
) -> None:
    for key, value in source.items():
        path = _join(prefix, key)
        existing = target.get(key)
        if isinstance(value, dict) and isinstance(existing, dict):
            if value:
                provenance.pop(path, None)  # an empty object leaf becomes a branch
            _merge_into(existing, value, prefix=path, layer=layer, provenance=provenance)
            continue
        _drop_subtree(provenance, path)
        target[key] = copy.deepcopy(value)
        if isinstance(value, dict) and value:
            _record_leaves(target[key], path, layer, provenance)
        else:
            provenance[path] = layer


def _record_leaves(node: dict[str, Any], prefix: str, layer: str, provenance: dict[str, str]) -> None:
    for key, value in node.items():
        path = _join(prefix, key)
        if isinstance(value, dict) and value:
            _record_leaves(value, path, layer, provenance)
        else:
            provenance[path] = layer


def _drop_subtree(provenance: dict[str, str], path: str) -> None:
    below = path + PATH_SEPARATOR
    for recorded in [p for p in provenance if p == path or p.startswith(below)]:
        del provenance[recorded]


def _sorted_copy(node: dict[str, Any]) -> dict[str, Any]:
    return {
        key: _sorted_copy(value) if isinstance(value, dict) else value
        for key, value in sorted(node.items())
    }


def _join(prefix: str, key: str) -> str:
    return f"{prefix}{PATH_SEPARATOR}{key}" if prefix else key


def _error(layer: str | None, message: str) -> ConfigMergeError:
    return ConfigMergeError(f"layer {layer!r}: {message}" if layer else message)
