"""Deep-merge layered JSON configuration with provenance and schema checks.

``merge_layers(layers, schema=None)`` folds an ordered sequence of
:class:`ConfigLayer` objects into a single configuration mapping.  Later
layers win:

- when both sides hold a mapping, the mappings are merged recursively;
- any other value (scalars and lists alike) replaces the earlier value;
- a mapping meeting a non-mapping at the same path is a conflict and raises
  :class:`ConfigMergeError` instead of silently dropping a section.

Every leaf of the merged result is attributed to the layer that supplied it.
Provenance is keyed by dotted path (``"server.port"``); an empty mapping that
ends up empty in the result counts as a leaf.

An optional schema restricts the keys a layer may use.  It is a nested mapping
whose values are either ``None`` (the key may hold any JSON value) or another
schema mapping (the key must hold a mapping obeying that sub-schema).  Unknown
keys raise :class:`ConfigMergeError` naming the layer and the dotted path.

Inputs are validated strictly: layer names must be unique non-empty strings,
keys must be non-empty strings without ``"."``, and values must be JSON values
(``None``, ``bool``, ``int``, finite ``float``, ``str``, lists and mappings).
Inputs are never mutated.  The result is deterministic: mapping keys are sorted
recursively and provenance is sorted by path.

Only the standard library is used.
"""

from __future__ import annotations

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

Path = tuple[str, ...]


class ConfigMergeError(ValueError):
    """Raised when a layer, schema or merge step is malformed."""


@dataclass(frozen=True)
class ConfigLayer:
    """One named configuration layer, e.g. ``defaults`` or ``env``."""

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
        _check_json_value(self.data, self.name, ())


@dataclass(frozen=True)
class MergeResult:
    """Merged configuration plus the layer that supplied each leaf."""

    config: dict[str, Any]
    provenance: dict[str, str] = field(default_factory=dict)

    def source_of(self, path: str) -> str:
        """Return the layer name that supplied the leaf at dotted ``path``."""
        try:
            return self.provenance[path]
        except KeyError:
            raise KeyError(f"no leaf at path {path!r}") from None


def layer_from_json(name: str, text: str) -> ConfigLayer:
    """Parse ``text`` as a JSON object and wrap it in a :class:`ConfigLayer`."""
    if not isinstance(text, str):
        raise ConfigMergeError(f"layer {name!r}: JSON text must be a string")
    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except (json.JSONDecodeError, ConfigMergeError) as exc:
        raise ConfigMergeError(f"layer {name!r}: invalid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise ConfigMergeError(f"layer {name!r}: top-level JSON must be an object")
    return ConfigLayer(name, data)


def merge_layers(
    layers: Sequence[ConfigLayer],
    schema: Mapping[str, Any] | None = None,
) -> MergeResult:
    """Merge ``layers`` in order (later wins) and track provenance."""
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise ConfigMergeError("layers must be a sequence of ConfigLayer")
    seen: set[str] = set()
    for layer in layers:
        if not isinstance(layer, ConfigLayer):
            raise ConfigMergeError(
                f"layers must contain ConfigLayer, got {type(layer).__name__}"
            )
        if layer.name in seen:
            raise ConfigMergeError(f"duplicate layer name {layer.name!r}")
        seen.add(layer.name)
    if schema is not None:
        _check_schema(schema, ())
        for layer in layers:
            _check_against_schema(layer.data, schema, layer.name, ())

    merged: dict[str, Any] = {}
    origins: dict[Path, str] = {}
    for layer in layers:
        _merge_into(merged, layer.data, layer.name, (), origins)

    provenance = {_dotted(path): origins[path] for path in sorted(origins)}
    return MergeResult(config=_sorted_copy(merged), provenance=provenance)


def _merge_into(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    prefix: Path,
    origins: dict[Path, str],
) -> None:
    if source:
        # The target mapping is gaining children, so it is no longer a leaf.
        origins.pop(prefix, None)
    elif prefix and not target:
        origins[prefix] = layer
    for key, value in source.items():
        path = prefix + (key,)
        current = target.get(key)
        if isinstance(value, Mapping):
            if key in target and not isinstance(current, dict):
                raise _conflict(layer, path, "a mapping", "a non-mapping")
            if key not in target:
                target[key] = {}
            _merge_into(target[key], value, layer, path, origins)
        else:
            if isinstance(current, dict):
                raise _conflict(layer, path, "a non-mapping", "a mapping")
            target[key] = _plain_copy(value)
            origins[path] = layer


def _conflict(layer: str, path: Path, new: str, old: str) -> ConfigMergeError:
    return ConfigMergeError(
        f"layer {layer!r}: cannot replace {old} with {new} at {_dotted(path)!r}"
    )


def _check_json_value(value: Any, layer: str, path: Path) -> None:
    where = _dotted(path) or "<root>"
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigMergeError(
                f"layer {layer!r}: non-finite number at {where!r}"
            )
        return
    if isinstance(value, Mapping):
        for key, child in value.items():
            _check_key(key, layer, path)
            _check_json_value(child, layer, path + (key,))
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _check_json_value(item, layer, path + (f"[{index}]",))
        return
    raise ConfigMergeError(
        f"layer {layer!r}: unsupported value type "
        f"{type(value).__name__} at {where!r}"
    )


def _check_key(key: Any, layer: str, path: Path) -> None:
    where = _dotted(path) or "<root>"
    if not isinstance(key, str) or not key:
        raise ConfigMergeError(
            f"layer {layer!r}: keys must be non-empty strings, got {key!r} "
            f"under {where!r}"
        )
    if "." in key:
        raise ConfigMergeError(
            f"layer {layer!r}: key {key!r} under {where!r} must not contain '.'"
        )


def _check_schema(schema: Any, path: Path) -> None:
    where = _dotted(path) or "<root>"
    if not isinstance(schema, Mapping):
        raise ConfigMergeError(f"schema at {where!r} must be a mapping")
    for key, child in schema.items():
        if not isinstance(key, str) or not key or "." in key:
            raise ConfigMergeError(
                f"schema key {key!r} under {where!r} must be a non-empty "
                "string without '.'"
            )
        if child is not None:
            _check_schema(child, path + (key,))


def _check_against_schema(
    data: Mapping[str, Any], schema: Mapping[str, Any], layer: str, path: Path
) -> None:
    for key in sorted(data):
        child_path = path + (key,)
        if key not in schema:
            raise ConfigMergeError(
                f"layer {layer!r}: unknown key {_dotted(child_path)!r}"
            )
        sub_schema = schema[key]
        if sub_schema is None:
            continue
        if not isinstance(data[key], Mapping):
            raise ConfigMergeError(
                f"layer {layer!r}: {_dotted(child_path)!r} must be a mapping"
            )
        _check_against_schema(data[key], sub_schema, layer, child_path)


def _plain_copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_copy(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_plain_copy(item) for item in value]
    return value


def _sorted_copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _sorted_copy(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sorted_copy(item) for item in value]
    return value


def _dotted(path: Path) -> str:
    return ".".join(path)


def _reject_constant(token: str) -> Any:
    raise ConfigMergeError(f"non-finite number {token}")
