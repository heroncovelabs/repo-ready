"""Deep-merge layered JSON-style config dicts with provenance and schema checks.

Layers are applied in the order given; a later layer overrides an earlier one.
Nested dicts are merged key by key, while any other value (scalar, list, or an
empty dict) replaces what was there before.  Every leaf of the result records
the name of the layer that supplied it, keyed by its key path.

Values must be JSON-compatible: ``None``, ``bool``, ``int``, finite ``float``,
``str``, ``list`` and ``dict`` with non-empty ``str`` keys.  Inputs are never
mutated and results never alias them.  Output keys are sorted, so identical
input always yields identical output.

Errors:

* ``TypeError`` for arguments or values of the wrong Python type.
* :class:`ConfigMergeError` (a ``ValueError``) for malformed content: empty or
  duplicate layer names, empty keys, non-finite floats, excessive nesting,
  invalid JSON text.
* :class:`ConfigValidationError` (a ``ConfigMergeError``) when a merged result
  does not satisfy the schema.

Only the standard library is used.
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
    "ConfigMergeError",
    "ConfigValidationError",
    "MergeResult",
    "deep_merge",
    "merge_layers",
    "parse_layer_json",
    "validate_schema_keys",
]

MAX_DEPTH = 32

Path = tuple[str, ...]


class ConfigMergeError(ValueError):
    """Raised when config content is malformed."""


class ConfigValidationError(ConfigMergeError):
    """Raised when a merged config does not match the schema."""


@dataclass(frozen=True)
class ConfigLayer:
    """A named config layer. ``name`` is used for provenance."""

    name: str
    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        _check_layer_name(self.name)
        if not isinstance(self.data, Mapping):
            raise TypeError(
                f"layer {self.name!r} data must be a mapping, "
                f"got {type(self.data).__name__}"
            )
        _validate_value(dict(self.data), (), 0)


@dataclass(frozen=True)
class MergeResult:
    """Merged values plus, for each leaf path, the layer that set it."""

    values: dict[str, Any]
    provenance: dict[Path, str] = field(default_factory=dict)

    def source_of(self, path: Sequence[str]) -> str:
        """Return the name of the layer that supplied the leaf at ``path``."""
        if not isinstance(path, (tuple, list)):
            raise TypeError(
                f"path must be a tuple or list of str, got {type(path).__name__}"
            )
        key = tuple(path)
        if not key:
            raise ConfigMergeError("path must not be empty")
        for part in key:
            if not isinstance(part, str):
                raise TypeError(f"path parts must be str, got {type(part).__name__}")
        if key not in self.provenance:
            raise KeyError(".".join(key))
        return self.provenance[key]


def _check_layer_name(name: object) -> None:
    if not isinstance(name, str):
        raise TypeError(f"layer name must be str, got {type(name).__name__}")
    if not name.strip():
        raise ConfigMergeError("layer name must not be empty")


def _validate_value(value: object, path: Path, depth: int) -> None:
    """Check that ``value`` is JSON-compatible; ``path`` is used in messages."""
    if depth > MAX_DEPTH:
        raise ConfigMergeError(f"nesting deeper than {MAX_DEPTH} at {_fmt(path)}")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigMergeError(f"non-finite float at {_fmt(path)}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_value(item, path + (f"[{index}]",), depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"keys must be str, got {type(key).__name__} at {_fmt(path)}"
                )
            if not key:
                raise ConfigMergeError(f"empty key at {_fmt(path)}")
            _validate_value(item, path + (key,), depth + 1)
        return
    raise TypeError(
        f"unsupported value type {type(value).__name__} at {_fmt(path)}"
    )


def _fmt(path: Path) -> str:
    return ".".join(path) if path else "<root>"


def _copy(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy(v) for v in value]
    return value


def _drop_provenance(provenance: dict[Path, str], path: Path) -> None:
    """Forget ``path`` and every provenance entry beneath it."""
    n = len(path)
    for key in [k for k in provenance if k[:n] == path]:
        del provenance[key]


def _apply_layer(
    target: dict[str, Any],
    provenance: dict[Path, str],
    layer_name: str,
    incoming: Mapping[str, Any],
    prefix: Path,
) -> None:
    for key, new in incoming.items():
        path = prefix + (key,)
        if isinstance(new, dict):
            existing = target.get(key)
            if not isinstance(existing, dict):
                _drop_provenance(provenance, path)
                target[key] = {}
                if not new:
                    provenance[path] = layer_name
                existing = target[key]
            _apply_layer(existing, provenance, layer_name, new, path)
        else:
            _drop_provenance(provenance, path)
            target[key] = _copy(new)
            provenance[path] = layer_name


def _sorted_tree(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _sorted_tree(value[k]) for k in sorted(value)}
    if isinstance(value, list):
        return [_sorted_tree(v) for v in value]
    return value


def merge_layers(
    layers: Sequence[ConfigLayer],
    schema: Mapping[str, Any] | None = None,
) -> MergeResult:
    """Merge ``layers`` in order (later wins) and return values with provenance.

    If ``schema`` is given, the merged result is checked with
    :func:`validate_schema_keys` and a :class:`ConfigValidationError` is raised
    on any violation.  An empty ``layers`` sequence yields an empty result.
    """
    if not isinstance(layers, (list, tuple)):
        raise TypeError(f"layers must be a list or tuple, got {type(layers).__name__}")
    seen: set[str] = set()
    values: dict[str, Any] = {}
    provenance: dict[Path, str] = {}
    for layer in layers:
        if not isinstance(layer, ConfigLayer):
            raise TypeError(
                f"each layer must be a ConfigLayer, got {type(layer).__name__}"
            )
        if layer.name in seen:
            raise ConfigMergeError(f"duplicate layer name {layer.name!r}")
        seen.add(layer.name)
        _apply_layer(values, provenance, layer.name, layer.data, ())
    if schema is not None:
        validate_schema_keys(values, schema)
    return MergeResult(
        values=_sorted_tree(values),
        provenance={k: provenance[k] for k in sorted(provenance)},
    )


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``base`` deep-merged with ``override``; neither input is mutated."""
    if not isinstance(base, Mapping):
        raise TypeError(f"base must be a mapping, got {type(base).__name__}")
    if not isinstance(override, Mapping):
        raise TypeError(f"override must be a mapping, got {type(override).__name__}")
    layers = [
        ConfigLayer("base", base),
        ConfigLayer("override", override),
    ]
    return merge_layers(layers).values


def validate_schema_keys(values: Mapping[str, Any], schema: Mapping[str, Any]) -> None:
    """Check ``values`` against ``schema``.

    A schema node is either a mapping (a nested object whose keys are
    allowed) or a type / non-empty tuple of types (a leaf).  Unknown keys,
    wrong leaf types and non-dict values where an object is expected are
    rejected.  ``bool`` is not accepted where ``int`` alone is listed.
    """
    if not isinstance(values, Mapping):
        raise TypeError(f"values must be a mapping, got {type(values).__name__}")
    _check_schema_node(schema, ())
    _check_against_schema(values, schema, ())


def _check_schema_node(node: object, path: Path) -> None:
    if isinstance(node, Mapping):
        for key, child in node.items():
            if not isinstance(key, str) or not key:
                raise TypeError(f"schema keys must be non-empty str at {_fmt(path)}")
            _check_schema_node(child, path + (key,))
        return
    if isinstance(node, type):
        return
    if isinstance(node, tuple) and node and all(isinstance(t, type) for t in node):
        return
    raise TypeError(f"invalid schema node at {_fmt(path)}")


def _check_against_schema(value: Mapping[str, Any], schema: Mapping[str, Any], prefix: Path) -> None:
    for key, item in value.items():
        path = prefix + (key,)
        if key not in schema:
            raise ConfigValidationError(f"unknown key {_fmt(path)}")
        node = schema[key]
        if isinstance(node, Mapping):
            if not isinstance(item, dict):
                raise ConfigValidationError(
                    f"{_fmt(path)} must be an object, got {type(item).__name__}"
                )
            _check_against_schema(item, node, path)
            continue
        types = node if isinstance(node, tuple) else (node,)
        if isinstance(item, bool) and bool not in types:
            raise ConfigValidationError(f"{_fmt(path)} must not be bool")
        if not isinstance(item, types):
            expected = ", ".join(t.__name__ for t in types)
            raise ConfigValidationError(
                f"{_fmt(path)} must be {expected}, got {type(item).__name__}"
            )


def parse_layer_json(name: str, text: str) -> ConfigLayer:
    """Parse JSON ``text`` whose top level must be an object into a layer."""
    _check_layer_name(name)
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")

    def _reject_constant(token: str) -> None:
        raise ConfigMergeError(f"non-finite number {token} is not allowed")

    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ConfigMergeError(f"invalid JSON in layer {name!r}: {exc.msg}") from exc
    except RecursionError as exc:
        raise ConfigMergeError(f"JSON in layer {name!r} is nested too deeply") from exc
    if not isinstance(data, dict):
        raise ConfigMergeError(
            f"layer {name!r} must be a JSON object, got {type(data).__name__}"
        )
    return ConfigLayer(name, data)
