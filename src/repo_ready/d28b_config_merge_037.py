"""Deep-merge layered JSON-style config dicts with provenance and schema checks.

Variant d28b-037. Stdlib only, fully deterministic.

Semantics
- Layers are applied in the order given; later layers override earlier ones.
- Mappings are merged recursively by key. Any other value (including lists and
  scalars) replaces the earlier value wholesale; lists are never concatenated.
- Provenance maps every leaf path (dot-joined keys) of the merged result to the
  name of the layer that last set it. Empty mappings are leaves too.
- Output dicts have their keys sorted, and provenance is sorted by path, so the
  result does not depend on dict insertion order.

Validation
- Layer names are non-empty, unique strings without surrounding whitespace.
- Keys are non-empty strings without ``"."`` (it is the path separator).
- Values must be JSON-compatible: ``None``, ``bool``, ``int``, finite ``float``,
  ``str``, ``list`` and ``dict``. Tuples, sets, NaN and infinities are rejected.
- Nesting deeper than ``MAX_DEPTH`` is rejected.
- An optional schema is a nested mapping. Each leaf is a type or a tuple of
  types matched exactly (``bool`` is not ``int``); a nested mapping allows a
  nested object. Keys absent from the schema are rejected.

All failures raise a subclass of ``ConfigError`` (itself a ``ValueError``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Union

__all__ = [
    "MAX_DEPTH",
    "PATH_SEPARATOR",
    "ConfigError",
    "ConfigInputError",
    "ConfigLayer",
    "ConfigSchemaError",
    "MergeResult",
    "SchemaNode",
    "merge_layers",
    "parse_layer_json",
    "validate_against_schema",
]

MAX_DEPTH = 32
PATH_SEPARATOR = "."

SchemaNode = Union[type, tuple[type, ...], Mapping[str, Any]]


class ConfigError(ValueError):
    """Base class for every error raised by this module."""


class ConfigInputError(ConfigError):
    """A layer name, key or value is malformed."""


class ConfigSchemaError(ConfigError):
    """Merged or layer data does not satisfy the schema."""


@dataclass(frozen=True)
class ConfigLayer:
    """One named config layer. ``data`` is copied into a plain dict on creation."""

    name: str
    data: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_layer_name(self.name)
        if not isinstance(self.data, Mapping):
            raise ConfigInputError(
                f"layer {self.name!r}: data must be a mapping, got {type(self.data).__name__}"
            )
        _check_value(self.data, "", 0, self.name)
        object.__setattr__(self, "data", _plain_copy(self.data))


@dataclass(frozen=True)
class MergeResult:
    """Merged values plus a read-only provenance map of leaf path -> layer name."""

    values: dict[str, Any]
    provenance: Mapping[str, str]


def merge_layers(
    layers: Sequence[ConfigLayer],
    schema: Mapping[str, SchemaNode] | None = None,
) -> MergeResult:
    """Deep-merge ``layers`` in order and optionally validate against ``schema``.

    An empty sequence yields empty values and empty provenance.
    """
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise ConfigInputError("layers must be a sequence of ConfigLayer")

    seen: set[str] = set()
    for layer in layers:
        if not isinstance(layer, ConfigLayer):
            raise ConfigInputError(
                f"every layer must be a ConfigLayer, got {type(layer).__name__}"
            )
        if layer.name in seen:
            raise ConfigInputError(f"duplicate layer name {layer.name!r}")
        seen.add(layer.name)

    if schema is not None:
        _check_schema_definition(schema, "")

    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer in layers:
        _merge_into(values, provenance, layer.data, layer.name, "")

    if schema is not None:
        validate_against_schema(values, schema)

    return MergeResult(
        values=_sorted_copy(values),
        provenance=MappingProxyType(dict(sorted(provenance.items()))),
    )


def parse_layer_json(name: str, text: str) -> ConfigLayer:
    """Parse a JSON object text into a ``ConfigLayer``.

    Duplicate object keys and the non-standard constants NaN/Infinity are
    rejected. The top-level JSON value must be an object.
    """
    if not isinstance(text, str):
        raise ConfigInputError(f"layer {name!r}: JSON text must be a string")

    def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                raise ConfigInputError(f"layer {name!r}: duplicate key {key!r}")
            out[key] = value
        return out

    def _reject_constant(token: str) -> Any:
        raise ConfigInputError(f"layer {name!r}: non-standard JSON constant {token}")

    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_no_duplicates,
            parse_constant=_reject_constant,
        )
    except json.JSONDecodeError as exc:
        raise ConfigInputError(f"layer {name!r}: invalid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ConfigInputError(f"layer {name!r}: top-level JSON value must be an object")
    return ConfigLayer(name=name, data=parsed)


def validate_against_schema(
    values: Mapping[str, Any],
    schema: Mapping[str, SchemaNode],
) -> None:
    """Raise ``ConfigSchemaError`` unless ``values`` matches ``schema`` exactly.

    Every key must be declared, and every leaf must have one of its declared
    types. A declared nested mapping requires a mapping value.
    """
    _check_schema_definition(schema, "")
    _validate_node(values, schema, "")


# --- internals -------------------------------------------------------------


def _check_layer_name(name: Any) -> None:
    if not isinstance(name, str) or not name:
        raise ConfigInputError("layer name must be a non-empty string")
    if name != name.strip():
        raise ConfigInputError(f"layer name {name!r} has surrounding whitespace")


def _check_key(key: Any, where: str, layer: str | None) -> None:
    prefix = f"layer {layer!r}: " if layer is not None else ""
    if not isinstance(key, str) or not key:
        raise ConfigInputError(f"{prefix}key at {where or '<root>'} must be a non-empty string")
    if PATH_SEPARATOR in key:
        raise ConfigInputError(f"{prefix}key {key!r} must not contain {PATH_SEPARATOR!r}")


def _check_value(value: Any, path: str, depth: int, layer: str) -> None:
    where = path or "<root>"
    if depth > MAX_DEPTH:
        raise ConfigInputError(f"layer {layer!r}: nesting deeper than {MAX_DEPTH} at {where}")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigInputError(f"layer {layer!r}: non-finite float at {where}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _check_value(item, f"{path}[{index}]", depth + 1, layer)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _check_key(key, path, layer)
            child = f"{path}{PATH_SEPARATOR}{key}" if path else key
            _check_value(item, child, depth + 1, layer)
        return
    raise ConfigInputError(
        f"layer {layer!r}: unsupported value type {type(value).__name__} at {where}"
    )


def _plain_copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain_copy(item) for item in value]
    return value


def _sorted_copy(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _sorted_copy(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sorted_copy(item) for item in value]
    return value


def _is_nonempty_mapping(value: Any) -> bool:
    return isinstance(value, Mapping) and len(value) > 0


def _merge_into(
    target: dict[str, Any],
    provenance: dict[str, str],
    source: Mapping[str, Any],
    layer: str,
    prefix: str,
) -> None:
    for key, incoming in source.items():
        path = f"{prefix}{key}"
        existing = target.get(key)
        if _is_nonempty_mapping(incoming) and _is_nonempty_mapping(existing):
            _merge_into(existing, provenance, incoming, layer, path + PATH_SEPARATOR)
            continue
        # Replace the whole subtree: drop provenance under the old value first.
        sub = path + PATH_SEPARATOR
        for stale in [p for p in provenance if p == path or p.startswith(sub)]:
            del provenance[stale]
        target[key] = _plain_copy(incoming)
        _record_leaves(target[key], path, layer, provenance)


def _record_leaves(value: Any, path: str, layer: str, provenance: dict[str, str]) -> None:
    if _is_nonempty_mapping(value):
        for key, item in value.items():
            _record_leaves(item, f"{path}{PATH_SEPARATOR}{key}", layer, provenance)
    else:
        provenance[path] = layer


def _check_schema_definition(schema: Any, path: str) -> None:
    if not isinstance(schema, Mapping):
        raise ConfigSchemaError(f"schema at {path or '<root>'} must be a mapping")
    for key, node in schema.items():
        _check_key(key, path, None)
        child = f"{path}{PATH_SEPARATOR}{key}" if path else key
        if isinstance(node, Mapping):
            _check_schema_definition(node, child)
            continue
        types = node if isinstance(node, tuple) else (node,)
        if not types or not all(isinstance(t, type) for t in types):
            raise ConfigSchemaError(
                f"schema at {child} must be a type, a tuple of types, or a mapping"
            )


def _validate_node(value: Any, schema: Mapping[str, Any], path: str) -> None:
    if not isinstance(value, Mapping):
        raise ConfigSchemaError(f"{path or '<root>'} must be an object")
    for key, item in value.items():
        child = f"{path}{PATH_SEPARATOR}{key}" if path else key
        if key not in schema:
            raise ConfigSchemaError(f"unknown key {child!r}")
        node = schema[key]
        if isinstance(node, Mapping):
            _validate_node(item, node, child)
            continue
        types = node if isinstance(node, tuple) else (node,)
        if type(item) not in types:
            names = ", ".join(t.__name__ for t in types)
            raise ConfigSchemaError(
                f"{child} must be of type {names}, got {type(item).__name__}"
            )
