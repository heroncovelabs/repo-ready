"""Deep-merge layered JSON config dicts with provenance and schema key checks.

Pure standard library.  Each :class:`ConfigLayer` pairs a unique ``name``
(for example ``"defaults"``, ``"site"`` or ``"env"``) with a JSON object.
:func:`merge_layers` applies the layers in order, later layers winning:

- two objects at the same path are merged key by key, recursively;
- any other value (scalar, list, or an object replacing a non-object)
  replaces the earlier value wholesale; lists are never concatenated.

The returned :class:`MergeResult` records, for every leaf path in dotted
form (``"db.port"``), the name of the layer that supplied its final value.
Empty objects count as leaves.  Keys of the merged config and of the
provenance map are sorted, so the output is deterministic regardless of
input key order, and the input layers are never mutated.

When ``allowed_keys`` is given, every leaf path of every layer must equal
an allowed dotted path or lie beneath one (``"logging"`` allows
``"logging.level"``); otherwise :class:`ConfigMergeError` lists the
unknown paths.  Values must be JSON compatible: ``None``, ``bool``,
``int``, finite ``float``, ``str``, ``list`` and ``dict`` with non-empty
string keys.  Keys of merged objects may not contain ``"."``.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ConfigLayer",
    "ConfigMergeError",
    "MergeResult",
    "layer_from_json",
    "merge_layers",
]

_SEPARATOR = "."


class ConfigMergeError(ValueError):
    """Raised when a layer, its content or the schema is malformed."""


@dataclass(frozen=True)
class ConfigLayer:
    """One named config layer; ``data`` must be a JSON object."""

    name: str
    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigMergeError("layer name must be a non-empty string")
        if not isinstance(self.data, Mapping):
            raise ConfigMergeError(
                f"layer {self.name!r}: data must be a JSON object, "
                f"got {type(self.data).__name__}"
            )
        _validate_object(self.data, self.name, "")


@dataclass(frozen=True)
class MergeResult:
    """The merged config and the layer name behind each leaf path."""

    config: dict[str, Any]
    provenance: dict[str, str]

    def source_of(self, path: str) -> str:
        """Return the layer that supplied ``path``; ``KeyError`` if unknown."""
        return self.provenance[path]


def layer_from_json(name: str, text: str) -> ConfigLayer:
    """Parse ``text`` as a JSON object and wrap it in a :class:`ConfigLayer`."""
    if not isinstance(text, str):
        raise ConfigMergeError(f"layer {name!r}: JSON text must be a string")
    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ConfigMergeError(f"layer {name!r}: invalid JSON: {exc}") from exc
    return ConfigLayer(name=name, data=data)


def merge_layers(
    layers: Sequence[ConfigLayer],
    *,
    allowed_keys: Iterable[str] | None = None,
) -> MergeResult:
    """Deep-merge ``layers`` in order, later layers overriding earlier ones."""
    if isinstance(layers, (str, bytes, Mapping)) or not isinstance(layers, Sequence):
        raise ConfigMergeError("layers must be a sequence of ConfigLayer")
    seen: set[str] = set()
    for layer in layers:
        if not isinstance(layer, ConfigLayer):
            raise ConfigMergeError(
                f"expected ConfigLayer, got {type(layer).__name__}"
            )
        if layer.name in seen:
            raise ConfigMergeError(f"duplicate layer name {layer.name!r}")
        seen.add(layer.name)

    if allowed_keys is not None:
        schema = _normalise_schema(allowed_keys)
        for layer in layers:
            unknown = [p for p in _leaf_paths(layer.data, "") if not _allowed(p, schema)]
            if unknown:
                raise ConfigMergeError(
                    f"layer {layer.name!r}: unknown keys: {', '.join(sorted(unknown))}"
                )

    config: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for layer in layers:
        _merge_into(config, layer.data, layer.name, "", provenance)
    return MergeResult(
        config=_sorted_object(config),
        provenance=dict(sorted(provenance.items())),
    )


def _reject_constant(token: str) -> Any:
    raise ConfigMergeError(f"non-finite number {token} is not valid JSON")


def _join(prefix: str, key: str) -> str:
    return f"{prefix}{_SEPARATOR}{key}" if prefix else key


def _validate_object(data: Mapping[Any, Any], layer: str, prefix: str) -> None:
    for key, value in data.items():
        if not isinstance(key, str) or not key:
            raise ConfigMergeError(
                f"layer {layer!r}: keys must be non-empty strings, got {key!r}"
                + (f" under {prefix!r}" if prefix else "")
            )
        if _SEPARATOR in key:
            raise ConfigMergeError(
                f"layer {layer!r}: key {key!r} must not contain {_SEPARATOR!r}"
            )
        path = _join(prefix, key)
        if isinstance(value, Mapping):
            _validate_object(value, layer, path)
        else:
            _validate_value(value, layer, path)


def _validate_value(value: Any, layer: str, path: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigMergeError(
                f"layer {layer!r}: {path!r} holds non-finite float {value!r}"
            )
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_value(item, layer, f"{path}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ConfigMergeError(
                    f"layer {layer!r}: keys must be non-empty strings, "
                    f"got {key!r} under {path!r}"
                )
            _validate_value(item, layer, f"{path}.{key}")
        return
    raise ConfigMergeError(
        f"layer {layer!r}: {path!r} holds unsupported type {type(value).__name__}"
    )


def _normalise_schema(allowed_keys: Iterable[str]) -> frozenset[str]:
    if isinstance(allowed_keys, (str, bytes)) or not isinstance(allowed_keys, Iterable):
        raise ConfigMergeError("allowed_keys must be an iterable of dotted paths")
    schema = set()
    for entry in allowed_keys:
        if not isinstance(entry, str) or not all(entry.split(_SEPARATOR)):
            raise ConfigMergeError(f"invalid schema key {entry!r}")
        schema.add(entry)
    return frozenset(schema)


def _allowed(path: str, schema: frozenset[str]) -> bool:
    parts = path.split(_SEPARATOR)
    return any(
        _SEPARATOR.join(parts[:end]) in schema for end in range(1, len(parts) + 1)
    )


def _leaf_paths(data: Mapping[str, Any], prefix: str) -> list[str]:
    paths = []
    for key, value in data.items():
        path = _join(prefix, key)
        if isinstance(value, Mapping) and value:
            paths.extend(_leaf_paths(value, path))
        else:
            paths.append(path)
    return paths


def _drop_provenance(provenance: dict[str, str], path: str) -> None:
    nested = path + _SEPARATOR
    for key in [k for k in provenance if k == path or k.startswith(nested)]:
        del provenance[key]


def _merge_into(
    target: dict[str, Any],
    source: Mapping[str, Any],
    layer: str,
    prefix: str,
    provenance: dict[str, str],
) -> None:
    for key, value in source.items():
        path = _join(prefix, key)
        existing = target.get(key)
        if isinstance(value, Mapping) and isinstance(existing, dict):
            if value:
                # The existing object may have been an empty-object leaf.
                provenance.pop(path, None)
                _merge_into(existing, value, layer, path, provenance)
            continue
        _drop_provenance(provenance, path)
        if isinstance(value, Mapping):
            target[key] = {}
            if value:
                _merge_into(target[key], value, layer, path, provenance)
            else:
                provenance[path] = layer
        else:
            target[key] = copy.deepcopy(value)
            provenance[path] = layer


def _sorted_object(data: dict[str, Any]) -> dict[str, Any]:
    return {
        key: _sorted_object(value) if isinstance(value, dict) else value
        for key, value in sorted(data.items())
    }
