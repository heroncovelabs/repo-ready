"""Deep-merge layered JSON-like config dicts with provenance and schema checks.

Pure standard library.  :func:`merge_configs` takes an ordered sequence of
:class:`ConfigLayer` objects (later layers win) and returns a
:class:`MergeResult` holding the merged data and, for every leaf value, the
name of the layer that supplied it.

Rules:

- Mappings are merged recursively; any other value (scalar, list, ``None``)
  replaces the earlier value wholesale.
- A mapping that replaces a non-mapping (or the reverse) replaces the whole
  subtree, and provenance for the discarded subtree is dropped.
- Keys must be non-empty strings without ``"."``, so that a leaf can be
  addressed by a dotted path such as ``"db.host"``.
- Values must be JSON-like: mappings, lists, strings, ints, floats, bools or
  ``None``.
- An optional ``schema`` maps allowed dotted leaf paths to the expected type
  (or tuple of types).  Unknown paths, and values of the wrong type, are
  rejected.  ``bool`` is not accepted where ``int`` is expected.

Output keys and provenance entries are sorted, so results are deterministic.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ConfigLayer",
    "MergeResult",
    "merge_configs",
]

_SCALAR_TYPES = (str, int, float, bool, type(None))


@dataclass(frozen=True)
class ConfigLayer:
    """A named config layer; later layers override earlier ones."""

    name: str
    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("layer name must be a non-empty string")
        if not isinstance(self.data, Mapping):
            raise TypeError(f"layer {self.name!r} data must be a mapping")


@dataclass(frozen=True)
class MergeResult:
    """Merged config plus provenance: dotted leaf path -> supplying layer name."""

    data: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, str] = field(default_factory=dict)


def merge_configs(
    layers: Sequence[ConfigLayer],
    schema: Mapping[str, type | tuple[type, ...]] | None = None,
) -> MergeResult:
    """Deep-merge ``layers`` in order and validate keys against ``schema``.

    Raises ``TypeError`` for wrong container or value types and ``ValueError``
    for invalid keys, unknown schema paths or type mismatches.
    """
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of ConfigLayer objects")
    checked_schema = _check_schema(schema) if schema is not None else None

    data: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer in layers:
        if not isinstance(layer, ConfigLayer):
            raise TypeError("layers must be a sequence of ConfigLayer objects")
        _merge_into(data, provenance, layer.data, layer.name, "", checked_schema)

    return MergeResult(data=_sorted_tree(data), provenance=dict(sorted(provenance.items())))


def _check_schema(schema: Any) -> dict[str, tuple[type, ...]]:
    if not isinstance(schema, Mapping):
        raise TypeError("schema must be a mapping of dotted paths to types")
    checked: dict[str, tuple[type, ...]] = {}
    for path, expected in schema.items():
        if not isinstance(path, str):
            raise TypeError(f"schema paths must be strings, got {type(path).__name__}")
        if not path or not all(path.split(".")):
            raise ValueError(f"schema path {path!r} has an empty segment")
        types = expected if isinstance(expected, tuple) else (expected,)
        if not types or not all(isinstance(t, type) for t in types):
            raise TypeError(f"schema type for {path!r} must be a type or a tuple of types")
        checked[path] = types
    return checked


def _check_key(key: Any) -> None:
    if not isinstance(key, str):
        raise TypeError(f"config keys must be strings, got {type(key).__name__}")
    if not key:
        raise ValueError("config keys must not be empty")
    if "." in key:
        raise ValueError(f"config key {key!r} must not contain '.'")


def _check_value(value: Any, path: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _check_key(key)
            _check_value(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_value(item, f"{path}[{index}]")
    elif not isinstance(value, _SCALAR_TYPES):
        raise TypeError(f"value at {path!r} is not JSON-like: {type(value).__name__}")


def _copy_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _copy_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_value(item) for item in value]
    return value


def _sorted_tree(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _sorted_tree(value[key]) for key in sorted(value)}
    return value


def _drop_provenance(provenance: dict[str, str], path: str) -> None:
    prefix = path + "."
    for key in [k for k in provenance if k == path or k.startswith(prefix)]:
        del provenance[key]


def _merge_into(
    target: dict[str, Any],
    provenance: dict[str, str],
    source: Mapping[str, Any],
    layer: str,
    prefix: str,
    schema: dict[str, tuple[type, ...]] | None,
) -> None:
    for key, value in source.items():
        _check_key(key)
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            if schema is not None and path in schema:
                raise ValueError(f"schema path {path!r} expects a value, not a mapping")
            if not isinstance(target.get(key), dict):
                _drop_provenance(provenance, path)
                target[key] = {}
            _merge_into(target[key], provenance, value, layer, f"{path}.", schema)
            continue

        _check_value(value, path)
        if schema is not None:
            if path not in schema:
                raise ValueError(f"unknown config key {path!r} (layer {layer!r})")
            if not isinstance(value, schema[path]) or (
                isinstance(value, bool) and bool not in schema[path]
            ):
                raise TypeError(
                    f"config key {path!r} from layer {layer!r} has wrong type "
                    f"{type(value).__name__}"
                )
        _drop_provenance(provenance, path)
        target[key] = _copy_value(value)
        provenance[path] = layer
