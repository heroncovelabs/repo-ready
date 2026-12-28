"""Deep-merge layered JSON configuration objects with provenance tracking.

A configuration is assembled from an ordered sequence of :class:`ConfigLayer`
objects (for example ``defaults``, ``site``, ``user``).  Later layers take
precedence over earlier ones:

- when both sides hold a JSON object, the objects are merged key by key;
- any other value (scalar, array, ``null``) replaces the earlier value
  wholesale, so arrays are never concatenated;
- an empty object merged onto an existing object changes nothing.

:func:`merge_layers` returns a :class:`MergeResult` whose ``provenance`` maps
the path of every leaf in the merged configuration (a tuple of keys) to the
name of the layer that supplied it.  Leaves are non-object values and empty
objects.

An optional schema restricts which keys may appear.  A schema is a mapping
from key to either ``None`` (any JSON value is accepted) or a nested schema
mapping (the value must be a JSON object whose keys are checked recursively).
Every layer is validated before anything is merged.

Inputs are validated strictly: keys must be strings, values must be JSON
values (``None``, ``bool``, ``int``, finite ``float``, ``str``, lists and
mappings), and layer names must be unique non-blank strings.  Every problem
raises :class:`ConfigMergeError`.  Output is deterministic: merged objects
have their keys sorted recursively and provenance is ordered by path.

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
    "Path",
    "format_path",
    "merge_layers",
    "parse_layer",
    "validate_schema_keys",
]

Path = tuple[str, ...]


class ConfigMergeError(ValueError):
    """Raised for malformed layers, schemas or schema violations."""


def format_path(path: Sequence[str]) -> str:
    """Render ``path`` as a dotted string; the root is rendered as ``<root>``."""
    return ".".join(path) if path else "<root>"


def _check_json_value(value: Any, path: Path) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigMergeError(
                f"{format_path(path)}: non-finite number {value!r} is not valid JSON"
            )
        return
    if isinstance(value, Mapping):
        _check_json_object(value, path)
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _check_json_value(item, path + (f"[{index}]",))
        return
    raise ConfigMergeError(
        f"{format_path(path)}: unsupported value type {type(value).__name__}"
    )


def _check_json_object(data: Any, path: Path) -> None:
    if not isinstance(data, Mapping):
        raise ConfigMergeError(
            f"{format_path(path)}: expected an object, got {type(data).__name__}"
        )
    for key, value in data.items():
        if not isinstance(key, str):
            raise ConfigMergeError(
                f"{format_path(path)}: object key {key!r} is not a string"
            )
        _check_json_value(value, path + (key,))


def _copy_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _copy_json(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_copy_json(item) for item in value]
    return value


@dataclass(frozen=True)
class ConfigLayer:
    """One named configuration layer holding a JSON object."""

    name: str
    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigMergeError(f"layer name must be a non-blank string, got {self.name!r}")
        try:
            _check_json_object(self.data, ())
        except ConfigMergeError as exc:
            raise ConfigMergeError(f"layer {self.name!r}: {exc}") from None
        # Detach from the caller's object so later mutation cannot leak in.
        object.__setattr__(self, "data", _copy_json(self.data))


@dataclass(frozen=True)
class MergeResult:
    """The merged configuration and the layer that supplied each leaf."""

    config: dict[str, Any]
    provenance: dict[Path, str] = field(default_factory=dict)

    def source_of(self, path: Sequence[str]) -> str:
        """Return the name of the layer that supplied the leaf at ``path``."""
        key = tuple(path)
        if key not in self.provenance:
            raise KeyError(format_path(key))
        return self.provenance[key]


def _check_schema(schema: Any, path: Path) -> None:
    if not isinstance(schema, Mapping):
        raise ConfigMergeError(
            f"schema {format_path(path)}: expected a mapping, got {type(schema).__name__}"
        )
    for key, node in schema.items():
        if not isinstance(key, str):
            raise ConfigMergeError(f"schema {format_path(path)}: key {key!r} is not a string")
        if node is not None:
            _check_schema(node, path + (key,))


def _validate_keys(data: Mapping[str, Any], schema: Mapping[str, Any], path: Path) -> None:
    for key in sorted(data):
        child = path + (key,)
        if key not in schema:
            raise ConfigMergeError(f"{format_path(child)}: key is not allowed by the schema")
        node = schema[key]
        if node is None:
            continue
        value = data[key]
        if not isinstance(value, Mapping):
            raise ConfigMergeError(
                f"{format_path(child)}: schema expects an object, got {type(value).__name__}"
            )
        _validate_keys(value, node, child)


def validate_schema_keys(layer: ConfigLayer, schema: Mapping[str, Any]) -> None:
    """Raise :class:`ConfigMergeError` if ``layer`` uses a key ``schema`` forbids.

    Keys are checked in sorted order, so the first reported violation is stable.
    """
    if not isinstance(layer, ConfigLayer):
        raise ConfigMergeError(f"expected a ConfigLayer, got {type(layer).__name__}")
    _check_schema(schema, ())
    try:
        _validate_keys(layer.data, schema, ())
    except ConfigMergeError as exc:
        raise ConfigMergeError(f"layer {layer.name!r}: {exc}") from None


def _drop_subtree(provenance: dict[Path, str], path: Path) -> None:
    size = len(path)
    for key in [key for key in provenance if key[:size] == path]:
        del provenance[key]


def _merge_into(
    target: dict[str, Any],
    source: Mapping[str, Any],
    path: Path,
    layer: str,
    provenance: dict[Path, str],
) -> None:
    for key, value in source.items():
        child = path + (key,)
        existing = target.get(key)
        if isinstance(value, Mapping) and isinstance(existing, dict):
            if value:
                # An empty object recorded as a leaf stops being one.
                provenance.pop(child, None)
                _merge_into(existing, value, child, layer, provenance)
            continue
        _drop_subtree(provenance, child)
        if isinstance(value, Mapping) and value:
            target[key] = {}
            _merge_into(target[key], value, child, layer, provenance)
        else:
            target[key] = _copy_json(value)
            provenance[child] = layer


def merge_layers(
    layers: Sequence[ConfigLayer],
    schema: Mapping[str, Any] | None = None,
) -> MergeResult:
    """Deep-merge ``layers`` in order, later layers overriding earlier ones.

    When ``schema`` is given, every layer is validated against it before
    merging.  An empty sequence yields an empty configuration.
    """
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise ConfigMergeError(f"layers must be a sequence, got {type(layers).__name__}")
    seen: set[str] = set()
    for index, layer in enumerate(layers):
        if not isinstance(layer, ConfigLayer):
            raise ConfigMergeError(
                f"layers[{index}]: expected a ConfigLayer, got {type(layer).__name__}"
            )
        if layer.name in seen:
            raise ConfigMergeError(f"duplicate layer name {layer.name!r}")
        seen.add(layer.name)
    if schema is not None:
        _check_schema(schema, ())
        for layer in layers:
            validate_schema_keys(layer, schema)

    merged: dict[str, Any] = {}
    provenance: dict[Path, str] = {}
    for layer in layers:
        _merge_into(merged, layer.data, (), layer.name, provenance)
    return MergeResult(
        config=_copy_json(merged),
        provenance={path: provenance[path] for path in sorted(provenance)},
    )


def _reject_constant(token: str) -> Any:
    raise ConfigMergeError(f"non-finite number {token} is not valid JSON")


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ConfigMergeError(f"duplicate object key {key!r}")
        result[key] = value
    return result


def parse_layer(name: str, text: str) -> ConfigLayer:
    """Parse ``text`` as a JSON object and wrap it in a :class:`ConfigLayer`.

    Duplicate object keys and ``NaN``/``Infinity`` literals are rejected.
    """
    if not isinstance(text, str):
        raise ConfigMergeError(f"layer {name!r}: text must be a str, got {type(text).__name__}")
    try:
        data = json.loads(
            text,
            object_pairs_hook=_reject_duplicates,
            parse_constant=_reject_constant,
        )
    except ConfigMergeError as exc:
        raise ConfigMergeError(f"layer {name!r}: {exc}") from None
    except json.JSONDecodeError as exc:
        raise ConfigMergeError(f"layer {name!r}: invalid JSON: {exc}") from None
    return ConfigLayer(name, data)
