"""Deep-merge layered JSON config objects with provenance and schema checks.

Pure standard library (variant d28b-147).

Each configuration layer is a :class:`ConfigLayer` holding a name and a JSON
object (a mapping with string keys).  :func:`merge_layers` deep-merges the
layers in order, so later layers override earlier ones:

- nested objects are merged key by key;
- any other value (scalar, list, ``None``, or an empty object) replaces the
  value of earlier layers as a whole; lists are never concatenated.

The result is a :class:`MergedConfig` whose ``provenance`` maps every leaf
path (dot-separated keys, e.g. ``"db.port"``) to the name of the layer that
supplied its final value.  Leaves are scalars, lists and empty objects.

An optional *schema* maps dotted leaf paths to the expected Python type(s).
When a schema is given, every leaf of every layer must be listed in it
(unknown keys are rejected) and must have an instance of an expected type.
``bool`` is never accepted where only ``int``/``float`` are expected.

Invalid input raises :class:`TypeError` for the wrong type of a value and
:class:`ValueError` for a wrong value (empty names, dotted keys, non-finite
numbers, duplicate layer names, excessive nesting, ...).  Output ordering is
deterministic: keys and provenance paths are sorted.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "ConfigLayer",
    "MergedConfig",
    "Schema",
    "load_layer_json",
    "merge_layers",
]

#: Maximum nesting depth of objects and lists in a layer.
MAX_DEPTH = 32

#: Schema: dotted leaf path -> expected type, or a non-empty tuple of types.
Schema = Mapping[str, "type | tuple[type, ...]"]


def _check_key(key: object, where: str) -> str:
    if not isinstance(key, str):
        raise TypeError(f"{where}: object keys must be str, got {type(key).__name__}")
    if key == "":
        raise ValueError(f"{where}: object keys must not be empty")
    if "." in key:
        raise ValueError(f"{where}: key {key!r} must not contain '.'")
    return key


def _validate_json(value: object, where: str, depth: int = 0) -> None:
    """Check that *value* is JSON-compatible, raising on anything else."""
    if depth > MAX_DEPTH:
        raise ValueError(f"{where}: nesting deeper than {MAX_DEPTH} levels")
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where}: non-finite number {value!r}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json(item, f"{where}[{index}]", depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _check_key(key, where)
            _validate_json(item, f"{where}.{key}", depth + 1)
        return
    raise TypeError(f"{where}: unsupported value type {type(value).__name__}")


def _copy_json(value: Any) -> Any:
    """Return a fresh copy of already-validated JSON data."""
    if isinstance(value, dict):
        return {key: _copy_json(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_copy_json(item) for item in value]
    return value


def _iter_leaves(data: Mapping[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    """Yield ``(dotted path, value)`` for leaves; empty objects are leaves."""
    leaves: list[tuple[str, Any]] = []
    for key in sorted(data):
        path = f"{prefix}{key}"
        value = data[key]
        if isinstance(value, dict) and value:
            leaves.extend(_iter_leaves(value, path + "."))
        else:
            leaves.append((path, value))
    return leaves


def _matches(value: object, expected: tuple[type, ...]) -> bool:
    if isinstance(value, bool) and bool not in expected:
        return False
    return isinstance(value, expected)


def _normalise_schema(schema: object) -> dict[str, tuple[type, ...]]:
    if not isinstance(schema, Mapping):
        raise TypeError(f"schema must be a mapping, got {type(schema).__name__}")
    normalised: dict[str, tuple[type, ...]] = {}
    for path, expected in schema.items():
        if not isinstance(path, str):
            raise TypeError(f"schema keys must be str, got {type(path).__name__}")
        if path == "" or any(part == "" for part in path.split(".")):
            raise ValueError(f"schema path {path!r} is not a valid dotted key")
        types = expected if isinstance(expected, tuple) else (expected,)
        if not types:
            raise ValueError(f"schema path {path!r} has no expected types")
        for item in types:
            if not isinstance(item, type):
                raise TypeError(f"schema path {path!r} expects types, got {item!r}")
        normalised[path] = types
    return normalised


@dataclass(frozen=True)
class ConfigLayer:
    """A named configuration layer; ``data`` is a private, validated copy."""

    name: str
    data: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"layer name must be str, got {type(self.name).__name__}")
        if self.name.strip() == "":
            raise ValueError("layer name must not be empty")
        if not isinstance(self.data, Mapping):
            raise TypeError(f"layer {self.name!r} data must be a mapping")
        if not isinstance(self.data, dict):
            object.__setattr__(self, "data", dict(self.data))
        _validate_json(self.data, f"layer {self.name!r}")
        object.__setattr__(self, "data", _copy_json(self.data))


@dataclass(frozen=True)
class MergedConfig:
    """Result of :func:`merge_layers`.

    ``values`` is the merged JSON object, ``provenance`` maps each leaf path
    to the name of the layer that set it, and ``layers`` lists the layer names
    in merge order.
    """

    values: Mapping[str, Any]
    provenance: Mapping[str, str]
    layers: tuple[str, ...]

    def source_of(self, path: str) -> str:
        """Return the layer that supplied the leaf at dotted *path*."""
        if not isinstance(path, str):
            raise TypeError(f"path must be str, got {type(path).__name__}")
        if path not in self.provenance:
            raise KeyError(path)
        return self.provenance[path]


def _drop_provenance(provenance: dict[str, str], path: str) -> None:
    for key in [k for k in provenance if k == path or k.startswith(path + ".")]:
        del provenance[key]


def _merge_into(
    target: dict[str, Any],
    provenance: dict[str, str],
    source: Mapping[str, Any],
    layer_name: str,
    prefix: str = "",
) -> None:
    for key in sorted(source):
        path = f"{prefix}{key}"
        value = source[key]
        existing = target.get(key)
        if isinstance(value, dict) and value:
            if not isinstance(existing, dict):
                _drop_provenance(provenance, path)
                existing = {}
                target[key] = existing
            provenance.pop(path, None)
            _merge_into(existing, provenance, value, layer_name, path + ".")
        else:
            _drop_provenance(provenance, path)
            target[key] = _copy_json(value)
            provenance[path] = layer_name


def merge_layers(
    layers: Sequence[ConfigLayer],
    schema: Schema | None = None,
) -> MergedConfig:
    """Deep-merge *layers* in order (later layers win) with provenance.

    If *schema* is not ``None``, every leaf of every layer must be a key of the
    schema and must match one of its expected types; otherwise ``ValueError``
    (unknown key) or ``TypeError`` (wrong type) is raised.
    """
    if not isinstance(layers, (list, tuple)):
        raise TypeError(f"layers must be a list or tuple, got {type(layers).__name__}")
    names: set[str] = set()
    for layer in layers:
        if not isinstance(layer, ConfigLayer):
            raise TypeError(f"layers must hold ConfigLayer, got {type(layer).__name__}")
        if layer.name in names:
            raise ValueError(f"duplicate layer name {layer.name!r}")
        names.add(layer.name)

    allowed = None if schema is None else _normalise_schema(schema)
    if allowed is not None:
        for layer in layers:
            for path, value in _iter_leaves(layer.data):
                if path not in allowed:
                    raise ValueError(f"layer {layer.name!r}: unknown key {path!r}")
                if not _matches(value, allowed[path]):
                    raise TypeError(
                        f"layer {layer.name!r}: {path!r} has type "
                        f"{type(value).__name__}, expected "
                        f"{' or '.join(t.__name__ for t in allowed[path])}"
                    )

    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer in layers:
        _merge_into(values, provenance, layer.data, layer.name)
    return MergedConfig(
        values=values,
        provenance=dict(sorted(provenance.items())),
        layers=tuple(layer.name for layer in layers),
    )


def load_layer_json(name: str, text: str) -> ConfigLayer:
    """Parse a JSON object text into a :class:`ConfigLayer` named *name*.

    ``NaN`` and infinities are rejected; the top level must be an object.
    """
    if not isinstance(text, str):
        raise TypeError(f"JSON text must be str, got {type(text).__name__}")

    def _reject_constant(token: str) -> None:
        raise ValueError(f"layer {name!r}: non-finite number {token}")

    data = json.loads(text, parse_constant=_reject_constant)
    if not isinstance(data, dict):
        raise ValueError(f"layer {name!r}: top-level JSON must be an object")
    return ConfigLayer(name=name, data=data)
