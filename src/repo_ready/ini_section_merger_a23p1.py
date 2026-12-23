"""Merge layered INI configuration dictionaries with section provenance.

:func:`merge_ini_layers` takes ``(layer_name, sections)`` pairs ordered from
lowest to highest precedence, for example::

    [("defaults", {"server": {"host": "localhost", "port": "80"}}),
     ("local", {"server": {"port": "8080"}})]

A later layer overrides an earlier one, except for keys listed in
``protected``.  Changing a protected key that an earlier layer already set is
recorded as an :class:`OverrideViolation` and the earlier value is kept.

Names follow :mod:`configparser` conventions: section names are case-sensitive
and key names are case-insensitive (lowercased).  ``DEFAULT`` is an ordinary
section here; its keys are not inherited by other sections.

Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ANY_KEY",
    "MergeResult",
    "OverrideViolation",
    "merge_ini_layers",
]

#: Used as the key of a ``protected`` pair to protect every key in a section.
ANY_KEY = "*"

_Sections = dict[str, dict[str, "str | None"]]


@dataclass(frozen=True)
class OverrideViolation:
    """A rejected attempt to change a protected key.

    ``kept_value`` was supplied by ``kept_layer`` and remains in effect;
    ``rejected_value`` is what ``rejected_layer`` tried to set.
    """

    section: str
    key: str
    kept_layer: str
    kept_value: str | None
    rejected_layer: str
    rejected_value: str | None


@dataclass(frozen=True)
class MergeResult:
    """The outcome of a merge.

    ``config`` maps section to key to effective value.  ``section_provenance``
    maps each section to the layers that declared it, in precedence order,
    including layers whose overrides were rejected.  ``key_provenance`` maps
    section to key to the layer that introduced the effective value; a later
    layer repeating the same value does not take over.  Sections and keys are
    in sorted order.  ``violations`` are ordered by layer precedence, then
    section, then key.
    """

    config: dict[str, dict[str, str | None]]
    section_provenance: dict[str, tuple[str, ...]]
    key_provenance: dict[str, dict[str, str]]
    violations: tuple[OverrideViolation, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when no disallowed override was attempted."""
        return not self.violations


def merge_ini_layers(
    layers: Sequence[tuple[str, Mapping[str, Mapping[str, str | None]]]],
    protected: Iterable[tuple[str, str]] = (),
) -> MergeResult:
    """Merge ``layers`` in order and report disallowed key overrides.

    ``protected`` holds ``(section, key)`` pairs that may be set once but not
    changed afterwards; a key of :data:`ANY_KEY` covers the whole section
    (keys first introduced by a later layer are still accepted).  Values must
    be strings, or ``None`` for keys written without a value.  Inputs are not
    modified.

    Raises :class:`TypeError` for wrongly typed input and :class:`ValueError`
    for empty names, repeated layer names, or keys in one section that differ
    only by case.
    """
    validated = _validate_layers(layers)
    guarded = _validate_protected(protected)

    config: _Sections = {}
    section_layers: dict[str, list[str]] = {}
    origins: dict[str, dict[str, str]] = {}
    violations: list[OverrideViolation] = []

    for layer, sections in validated:
        for section, options in sorted(sections.items()):
            merged = config.setdefault(section, {})
            origin = origins.setdefault(section, {})
            section_layers.setdefault(section, []).append(layer)
            for key, value in sorted(options.items()):
                if key in merged:
                    if merged[key] == value:
                        continue
                    if (section, key) in guarded or (section, ANY_KEY) in guarded:
                        violations.append(
                            OverrideViolation(
                                section, key, origin[key], merged[key], layer, value
                            )
                        )
                        continue
                merged[key] = value
                origin[key] = layer

    names = sorted(config)
    return MergeResult(
        config={name: dict(sorted(config[name].items())) for name in names},
        section_provenance={name: tuple(section_layers[name]) for name in names},
        key_provenance={name: dict(sorted(origins[name].items())) for name in names},
        violations=tuple(violations),
    )


def _require_name(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{what} must not be empty")
    return value


def _validate_layers(layers: object) -> list[tuple[str, _Sections]]:
    """Return a normalized copy of ``layers``, checking everything up front."""
    if not isinstance(layers, (list, tuple)):
        raise TypeError("layers must be a list or tuple of (name, sections) pairs")
    validated: list[tuple[str, _Sections]] = []
    seen: set[str] = set()
    for entry in layers:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError("each layer must be a (name, sections) tuple")
        layer = _require_name(entry[0], "layer name")
        if layer in seen:
            raise ValueError(f"duplicate layer name: {layer!r}")
        seen.add(layer)
        validated.append((layer, _validate_sections(layer, entry[1])))
    return validated


def _validate_sections(layer: str, sections: object) -> _Sections:
    if not isinstance(sections, Mapping):
        raise TypeError(f"layer {layer!r} sections must be a mapping")
    result: _Sections = {}
    for section, options in sections.items():
        _require_name(section, f"section name in layer {layer!r}")
        if not isinstance(options, Mapping):
            raise TypeError(f"section {section!r} in layer {layer!r} must be a mapping")
        normalized = result[section] = {}
        for raw_key, value in options.items():
            key = _require_name(raw_key, f"key in section {section!r}").lower()
            if key in normalized:
                raise ValueError(
                    f"duplicate key {key!r} in section {section!r} of layer {layer!r}"
                )
            if value is not None and not isinstance(value, str):
                raise TypeError(
                    f"value of {key!r} in section {section!r} of layer {layer!r} "
                    "must be a string or None"
                )
            normalized[key] = value
    return result


def _validate_protected(protected: object) -> frozenset[tuple[str, str]]:
    if isinstance(protected, (str, bytes, Mapping)) or not isinstance(protected, Iterable):
        raise TypeError("protected must be an iterable of (section, key) tuples")
    pairs: set[tuple[str, str]] = set()
    for pair in protected:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise TypeError("each protected entry must be a (section, key) tuple")
        section = _require_name(pair[0], "protected section")
        pairs.add((section, _require_name(pair[1], "protected key").lower()))
    return frozenset(pairs)
