"""Merge layered INI configuration dictionaries with provenance tracking.

Layers are merged in order; later layers override earlier ones, except for
keys declared as locked, whose overrides are rejected and reported.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

IniLayer = Mapping[str, Mapping[str, str]]


class IniMergeError(ValueError):
    """Raised when the merge input is invalid."""


@dataclass(frozen=True)
class Violation:
    """A rejected override of a locked key."""

    section: str
    key: str
    owner_layer: str
    attempted_layer: str
    kept_value: str
    rejected_value: str


@dataclass(frozen=True)
class MergeResult:
    """Merged data, per-key provenance and violations (all sorted)."""

    merged: dict[str, dict[str, str]]
    provenance: dict[str, dict[str, str]]
    violations: tuple[Violation, ...]


def _check_name(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise IniMergeError(f"{what} must be a non-empty string: {value!r}")
    return value


def _validate_locked(locked: Mapping[str, Sequence[str]] | None) -> dict[str, frozenset[str]]:
    if locked is None:
        return {}
    if not isinstance(locked, Mapping):
        raise IniMergeError("locked must be a mapping of section to keys")
    out: dict[str, frozenset[str]] = {}
    for section, keys in locked.items():
        _check_name(section, "locked section")
        if isinstance(keys, (str, bytes)) or not hasattr(keys, "__iter__"):
            raise IniMergeError(f"locked keys for [{section}] must be a collection of strings")
        out[section] = frozenset(_check_name(k, "locked key") for k in keys)
    return out


def _validate_layer(layer: object, name: str) -> None:
    if not isinstance(layer, Mapping):
        raise IniMergeError(f"layer {name!r} must be a mapping")
    for section, items in layer.items():
        _check_name(section, f"section name in layer {name!r}")
        if not isinstance(items, Mapping):
            raise IniMergeError(f"section [{section}] in layer {name!r} must be a mapping")
        for key, value in items.items():
            _check_name(key, f"key in [{section}] of layer {name!r}")
            if not isinstance(value, str):
                raise IniMergeError(
                    f"value for {section}.{key} in layer {name!r} must be a string"
                )


def merge_ini_layers(
    layers: Sequence[IniLayer],
    layer_names: Sequence[str] | None = None,
    locked: Mapping[str, Sequence[str]] | None = None,
) -> MergeResult:
    """Merge ``layers`` in order (later wins) and track where each value came from.

    ``locked`` maps section name to keys that may not be overridden once set by
    an earlier layer. A later attempt is recorded as a violation and the
    original value is kept. Re-setting a locked key is flagged even when the
    value is identical.
    """
    if isinstance(layers, (str, bytes, Mapping)) or not isinstance(layers, Sequence):
        raise IniMergeError("layers must be a sequence of mappings")
    if layer_names is None:
        names = [f"layer{i}" for i in range(len(layers))]
    else:
        if isinstance(layer_names, (str, bytes)) or len(layer_names) != len(layers):
            raise IniMergeError("layer_names must match layers in length")
        names = [_check_name(n, "layer name") for n in layer_names]
        if len(set(names)) != len(names):
            raise IniMergeError("layer names must be unique")
    locks = _validate_locked(locked)
    for layer, name in zip(layers, names):
        _validate_layer(layer, name)

    merged: dict[str, dict[str, str]] = {}
    prov: dict[str, dict[str, str]] = {}
    violations: list[Violation] = []
    for layer, name in zip(layers, names):
        for section in sorted(layer):
            items = layer[section]
            merged.setdefault(section, {})
            prov.setdefault(section, {})
            for key in sorted(items):
                value = items[key]
                if key in merged[section] and key in locks.get(section, frozenset()):
                    violations.append(
                        Violation(section, key, prov[section][key], name,
                                  merged[section][key], value)
                    )
                    continue
                merged[section][key] = value
                prov[section][key] = name
    return MergeResult(
        merged={s: dict(sorted(merged[s].items())) for s in sorted(merged)},
        provenance={s: dict(sorted(prov[s].items())) for s in sorted(prov)},
        violations=tuple(violations),
    )
