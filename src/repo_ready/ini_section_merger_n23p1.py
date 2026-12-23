"""Merge layered INI configuration dictionaries with section provenance.

Pure standard library.  :func:`merge_ini_layers` takes an ordered sequence of
``(layer_name, sections)`` pairs, lowest priority first, where ``sections`` is
a mapping of section name to a mapping of key to string value, for example::

    [("defaults", {"server": {"port": "8080", "host": "localhost"}}),
     ("site", {"server": {"port": "9090"}, "log": {"level": "info"}})]

Later layers override earlier ones key by key.  Keys are normalised like
:mod:`configparser` does (stripped and lower-cased); section names are only
stripped, so they stay case-sensitive.

The result records which layer supplied every final value (the first layer
that set it to that value) and which layers mention every section.
``locked`` names keys that may not be overridden once a layer has set them: a
mapping of section name to key names, where the key ``"*"`` locks every key in
that section.  A later layer that
tries to change a locked value produces an :class:`OverrideViolation` and the
earlier value is kept.  Re-stating the same value is not an override.

Invalid input raises :class:`TypeError` (wrong types) or :class:`ValueError`
(empty or duplicate names).  Output order is deterministic: sections and keys
appear in the order they are first introduced, violations in layer order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

__all__ = [
    "LOCK_ALL",
    "MergeResult",
    "OverrideViolation",
    "merge_ini_layers",
]

#: Key name in ``locked`` that locks every key of a section.
LOCK_ALL = "*"


@dataclass(frozen=True)
class OverrideViolation:
    """A later layer tried to change a locked key."""

    section: str
    key: str
    locked_by: str
    attempted_by: str
    kept_value: str
    rejected_value: str


@dataclass(frozen=True)
class MergeResult:
    """Merged sections plus per-key and per-section provenance."""

    sections: dict[str, dict[str, str]] = field(default_factory=dict)
    provenance: dict[str, dict[str, str]] = field(default_factory=dict)
    section_layers: dict[str, tuple[str, ...]] = field(default_factory=dict)
    violations: tuple[OverrideViolation, ...] = ()

    @property
    def ok(self) -> bool:
        """``True`` when no disallowed override was attempted."""
        return not self.violations


def _section_name(raw: object, context: str) -> str:
    if not isinstance(raw, str):
        raise TypeError(f"{context}: section name must be a string, got {type(raw).__name__}")
    name = raw.strip()
    if not name:
        raise ValueError(f"{context}: section name must not be empty")
    return name


def _key_name(raw: object, context: str) -> str:
    if not isinstance(raw, str):
        raise TypeError(f"{context}: key must be a string, got {type(raw).__name__}")
    key = raw.strip().lower()
    if not key:
        raise ValueError(f"{context}: key must not be empty")
    return key


def _normalise_locked(locked: Mapping[str, Iterable[str]] | None) -> dict[str, frozenset[str]]:
    if locked is None:
        return {}
    if not isinstance(locked, Mapping):
        raise TypeError(f"locked must be a mapping, got {type(locked).__name__}")
    result: dict[str, frozenset[str]] = {}
    for raw_section, raw_keys in locked.items():
        section = _section_name(raw_section, "locked")
        if isinstance(raw_keys, (str, bytes)) or not isinstance(raw_keys, Iterable):
            raise TypeError(f"locked[{section!r}] must be an iterable of key names")
        keys = {
            LOCK_ALL if raw_key == LOCK_ALL else _key_name(raw_key, f"locked[{section!r}]")
            for raw_key in raw_keys
        }
        result[section] = result.get(section, frozenset()) | keys
    return result


def _normalise_layer(name: str, sections: object) -> dict[str, dict[str, str]]:
    if not isinstance(sections, Mapping):
        raise TypeError(f"layer {name!r}: sections must be a mapping, got {type(sections).__name__}")
    result: dict[str, dict[str, str]] = {}
    for raw_section, entries in sections.items():
        section = _section_name(raw_section, f"layer {name!r}")
        if section in result:
            raise ValueError(f"layer {name!r}: duplicate section {section!r}")
        context = f"layer {name!r} section {section!r}"
        if not isinstance(entries, Mapping):
            raise TypeError(f"{context}: entries must be a mapping, got {type(entries).__name__}")
        values: dict[str, str] = {}
        for raw_key, value in entries.items():
            key = _key_name(raw_key, context)
            if key in values:
                raise ValueError(f"{context}: duplicate key {key!r}")
            if not isinstance(value, str):
                raise TypeError(f"{context} key {key!r}: value must be a string, got {type(value).__name__}")
            values[key] = value
        result[section] = values
    return result


def _is_locked(locked: Mapping[str, frozenset[str]], section: str, key: str) -> bool:
    keys = locked.get(section, frozenset())
    return key in keys or LOCK_ALL in keys


def merge_ini_layers(
    layers: Sequence[tuple[str, Mapping[str, Mapping[str, str]]]],
    locked: Mapping[str, Iterable[str]] | None = None,
) -> MergeResult:
    """Merge ``layers`` (lowest priority first), honouring ``locked`` keys."""
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of (name, sections) pairs, got {type(layers).__name__}")
    locked_keys = _normalise_locked(locked)

    sections: dict[str, dict[str, str]] = {}
    provenance: dict[str, dict[str, str]] = {}
    section_layers: dict[str, list[str]] = {}
    violations: list[OverrideViolation] = []
    seen_names: set[str] = set()

    for index, layer in enumerate(layers):
        if not isinstance(layer, tuple) or len(layer) != 2:
            raise TypeError(f"layers[{index}] must be a (name, sections) tuple")
        name, raw_sections = layer
        if not isinstance(name, str):
            raise TypeError(f"layers[{index}]: layer name must be a string, got {type(name).__name__}")
        if not name.strip():
            raise ValueError(f"layers[{index}]: layer name must not be empty")
        if name in seen_names:
            raise ValueError(f"duplicate layer name {name!r}")
        seen_names.add(name)

        for section, values in _normalise_layer(name, raw_sections).items():
            merged = sections.setdefault(section, {})
            origins = provenance.setdefault(section, {})
            section_layers.setdefault(section, []).append(name)
            for key, value in values.items():
                if key in merged and merged[key] != value and _is_locked(locked_keys, section, key):
                    violations.append(
                        OverrideViolation(
                            section=section,
                            key=key,
                            locked_by=origins[key],
                            attempted_by=name,
                            kept_value=merged[key],
                            rejected_value=value,
                        )
                    )
                    continue
                if key not in merged or merged[key] != value:
                    origins[key] = name
                    merged[key] = value

    return MergeResult(
        sections=sections,
        provenance=provenance,
        section_layers={section: tuple(names) for section, names in section_layers.items()},
        violations=tuple(violations),
    )
