"""Merge layered INI configuration dictionaries with section provenance.

Pure standard library.  :func:`merge_ini_layers` takes an ordered sequence of
``(layer_name, config)`` pairs, lowest precedence first, where each ``config``
is a ``{section: {key: value}}`` mapping such as one built from
:class:`configparser.ConfigParser`::

    [("defaults", {"server": {"port": "8080", "host": "localhost"}}),
     ("site", {"server": {"port": "9090"}})]

Later layers override earlier ones key by key.  Section names are case
sensitive and keys are case insensitive (lowercased), matching
:mod:`configparser`.  The returned :class:`MergeResult` records which layer
supplied every effective value (``provenance``) and every layer that touched
each section (``section_layers``).

``locked`` maps a section to the keys that must not be overridden once a layer
has set them (``"*"`` locks every key of the section).  A later layer that
tries to change a locked value is rejected: the earlier value is kept and an
:class:`OverrideViolation` is reported.  Re-stating the same value is allowed.

Output is deterministic: sections and keys are sorted, and violations follow
layer order, then section and key.  Malformed input raises :class:`TypeError`
or :class:`ValueError`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = [
    "WILDCARD",
    "MergeResult",
    "OverrideViolation",
    "merge_ini_layers",
]

#: Entry in ``locked`` that locks every key of a section.
WILDCARD = "*"


@dataclass(frozen=True)
class OverrideViolation:
    """A rejected attempt to change a locked key."""

    section: str
    key: str
    locked_by: str
    attempted_by: str
    kept_value: str
    rejected_value: str


@dataclass
class MergeResult:
    """Effective configuration plus provenance and rejected overrides."""

    sections: dict[str, dict[str, str]] = field(default_factory=dict)
    provenance: dict[str, dict[str, str]] = field(default_factory=dict)
    section_layers: dict[str, list[str]] = field(default_factory=dict)
    violations: list[OverrideViolation] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when no disallowed override was attempted."""
        return not self.violations

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view of the result."""
        return {
            "sections": {name: dict(keys) for name, keys in self.sections.items()},
            "provenance": {name: dict(keys) for name, keys in self.provenance.items()},
            "section_layers": {name: list(layers) for name, layers in self.section_layers.items()},
            "violations": [asdict(violation) for violation in self.violations],
        }


def _require_name(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{what} must be a non-empty string")
    return value


def _normalize_layer(layer_name: str, config: object) -> dict[str, dict[str, str]]:
    if not isinstance(config, Mapping):
        raise TypeError(f"layer {layer_name!r} must be a mapping of sections, got {type(config).__name__}")
    normalized: dict[str, dict[str, str]] = {}
    for section, keys in config.items():
        section = _require_name(section, f"section name in layer {layer_name!r}")
        if not isinstance(keys, Mapping):
            raise TypeError(
                f"section {section!r} in layer {layer_name!r} must be a mapping, got {type(keys).__name__}"
            )
        entries: dict[str, str] = {}
        for key, value in keys.items():
            key = _require_name(key, f"key in section {section!r} of layer {layer_name!r}").lower()
            if not isinstance(value, str):
                raise TypeError(
                    f"value of {section}.{key} in layer {layer_name!r} must be a string, "
                    f"got {type(value).__name__}"
                )
            if key in entries:
                raise ValueError(f"duplicate key {key!r} in section {section!r} of layer {layer_name!r}")
            entries[key] = value
        normalized[section] = entries
    return normalized


def _normalize_locked(locked: Mapping[str, Iterable[str]] | None) -> dict[str, frozenset[str]]:
    if locked is None:
        return {}
    if not isinstance(locked, Mapping):
        raise TypeError(f"locked must be a mapping of section to keys, got {type(locked).__name__}")
    normalized: dict[str, frozenset[str]] = {}
    for section, keys in locked.items():
        section = _require_name(section, "locked section name")
        if isinstance(keys, (str, bytes)) or not isinstance(keys, Iterable):
            raise TypeError(f"locked keys for section {section!r} must be an iterable of strings")
        normalized[section] = frozenset(_require_name(key, f"locked key in section {section!r}").lower() for key in keys)
    return normalized


def _is_locked(locked: Mapping[str, frozenset[str]], section: str, key: str) -> bool:
    keys = locked.get(section, frozenset())
    return WILDCARD in keys or key in keys


def merge_ini_layers(
    layers: Sequence[tuple[str, Mapping[str, Mapping[str, str]]]],
    *,
    locked: Mapping[str, Iterable[str]] | None = None,
) -> MergeResult:
    """Merge ``layers`` (lowest precedence first) into a :class:`MergeResult`.

    Raises :class:`TypeError` for wrongly typed input and :class:`ValueError`
    for empty or duplicate layer names, empty section or key names, and keys
    that collide within one section once lowercased.
    """
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of (name, config) pairs, got {type(layers).__name__}")
    locked_keys = _normalize_locked(locked)

    seen_names: set[str] = set()
    normalized_layers: list[tuple[str, dict[str, dict[str, str]]]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, tuple) or len(layer) != 2:
            raise TypeError(f"layer #{index} must be a (name, config) tuple")
        name = _require_name(layer[0], f"layer #{index} name")
        if name in seen_names:
            raise ValueError(f"duplicate layer name {name!r}")
        seen_names.add(name)
        normalized_layers.append((name, _normalize_layer(name, layer[1])))

    values: dict[str, dict[str, str]] = {}
    origins: dict[str, dict[str, str]] = {}
    section_layers: dict[str, list[str]] = {}
    violations: list[OverrideViolation] = []
    for name, config in normalized_layers:
        for section in sorted(config):
            section_layers.setdefault(section, []).append(name)
            section_values = values.setdefault(section, {})
            section_origins = origins.setdefault(section, {})
            for key in sorted(config[section]):
                value = config[section][key]
                if key in section_values and _is_locked(locked_keys, section, key):
                    if section_values[key] != value:
                        violations.append(
                            OverrideViolation(
                                section=section,
                                key=key,
                                locked_by=section_origins[key],
                                attempted_by=name,
                                kept_value=section_values[key],
                                rejected_value=value,
                            )
                        )
                    continue
                section_values[key] = value
                section_origins[key] = name

    return MergeResult(
        sections={section: dict(sorted(values[section].items())) for section in sorted(values)},
        provenance={section: dict(sorted(origins[section].items())) for section in sorted(origins)},
        section_layers={section: section_layers[section] for section in sorted(section_layers)},
        violations=violations,
    )
