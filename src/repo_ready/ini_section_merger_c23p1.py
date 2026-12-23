"""Merge layered INI configuration dictionaries with provenance tracking.

``merge_ini_layers(layers, protected_keys)`` takes ``(layer_name, sections)``
pairs ordered from lowest to highest precedence, where ``sections`` maps a
section name to a mapping of keys to string values.

Merge rules:

- a later layer wins for any key it defines;
- every section is kept, including empty ones, and records each layer that
  declared it, in precedence order;
- every key records the last layer that defined it;
- a ``(section, key)`` pair listed in ``protected_keys`` may be introduced by
  any layer, but a later layer that changes its value is flagged as an
  :class:`OverrideViolation`.  The violation is only reported; the later value
  is still merged.  Restating the same value is not an override.

Section names and keys are compared exactly as given (no case folding), and
``DEFAULT`` is treated as an ordinary section.

The result is deterministic: sections and keys are sorted, and violations are
ordered by layer precedence, then section, then key.

Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "IniMergeResult",
    "OverrideViolation",
    "merge_ini_layers",
]


@dataclass(frozen=True)
class OverrideViolation:
    """A protected key whose value was changed by a later layer.

    ``previous_layer`` and ``previous_value`` describe the definition that was
    in effect when ``layer`` replaced it with ``new_value``.
    """

    section: str
    key: str
    layer: str
    previous_layer: str
    previous_value: str
    new_value: str


@dataclass(frozen=True)
class IniMergeResult:
    """The outcome of merging INI layers.

    ``sections`` holds the merged values, ``section_layers`` the layers that
    declared each section, ``key_sources`` the layer that supplied each merged
    value, and ``violations`` the disallowed overrides.
    """

    sections: dict[str, dict[str, str]]
    section_layers: dict[str, tuple[str, ...]]
    key_sources: dict[str, dict[str, str]]
    violations: tuple[OverrideViolation, ...]


def _check_name(value: object, what: str) -> str:
    """Return ``value`` if it is a non-empty string, otherwise raise."""
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string, got {type(value).__name__}")
    if not value:
        raise ValueError(f"{what} must not be empty")
    return value


def _check_protected(protected_keys: object) -> frozenset[tuple[str, str]]:
    """Validate ``protected_keys`` and return it as a set of pairs."""
    if isinstance(protected_keys, (str, bytes)) or not isinstance(
        protected_keys, Iterable
    ):
        raise TypeError("protected_keys must be an iterable of (section, key) tuples")
    pairs: set[tuple[str, str]] = set()
    for pair in protected_keys:
        if not isinstance(pair, tuple):
            raise TypeError("each protected key must be a (section, key) tuple")
        if len(pair) != 2:
            raise ValueError("each protected key must be a (section, key) tuple")
        section = _check_name(pair[0], "protected section name")
        key = _check_name(pair[1], "protected key name")
        pairs.add((section, key))
    return frozenset(pairs)


def _check_layers(
    layers: object,
) -> list[tuple[str, dict[str, dict[str, str]]]]:
    """Validate ``layers`` and return a copy with sorted sections and keys."""
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of (name, sections) pairs")
    checked: list[tuple[str, dict[str, dict[str, str]]]] = []
    seen: set[str] = set()
    for layer in layers:
        if not isinstance(layer, (tuple, list)):
            raise TypeError("each layer must be a (name, sections) pair")
        if len(layer) != 2:
            raise ValueError("each layer must be a (name, sections) pair")
        name = _check_name(layer[0], "layer name")
        if name in seen:
            raise ValueError(f"duplicate layer name: {name!r}")
        seen.add(name)
        sections = layer[1]
        if not isinstance(sections, Mapping):
            raise TypeError(f"sections of layer {name!r} must be a mapping")
        for section in sections:
            _check_name(section, f"section name in layer {name!r}")
        copied: dict[str, dict[str, str]] = {}
        for section in sorted(sections):
            options = sections[section]
            if not isinstance(options, Mapping):
                raise TypeError(
                    f"section {section!r} of layer {name!r} must be a mapping"
                )
            for key in options:
                _check_name(key, f"key in section {section!r} of layer {name!r}")
            copied[section] = {}
            for key in sorted(options):
                value = options[key]
                if not isinstance(value, str):
                    raise TypeError(
                        f"value of {section!r}.{key!r} in layer {name!r} "
                        "must be a string"
                    )
                copied[section][key] = value
        checked.append((name, copied))
    return checked


def merge_ini_layers(
    layers: Sequence[tuple[str, Mapping[str, Mapping[str, str]]]],
    protected_keys: Iterable[tuple[str, str]] = (),
) -> IniMergeResult:
    """Merge ``layers`` in precedence order and flag disallowed overrides.

    The inputs are not modified.  Raises :class:`TypeError` for wrongly typed
    input and :class:`ValueError` for empty names, malformed pairs or duplicate
    layer names.
    """
    protected = _check_protected(protected_keys)
    values: dict[str, dict[str, str]] = {}
    sources: dict[str, dict[str, str]] = {}
    declared: dict[str, list[str]] = {}
    violations: list[OverrideViolation] = []

    for name, sections in _check_layers(layers):
        for section, options in sections.items():
            declared.setdefault(section, []).append(name)
            merged = values.setdefault(section, {})
            origin = sources.setdefault(section, {})
            for key, value in options.items():
                if (
                    (section, key) in protected
                    and key in merged
                    and merged[key] != value
                ):
                    violations.append(
                        OverrideViolation(
                            section=section,
                            key=key,
                            layer=name,
                            previous_layer=origin[key],
                            previous_value=merged[key],
                            new_value=value,
                        )
                    )
                merged[key] = value
                origin[key] = name

    ordered = sorted(values)
    return IniMergeResult(
        sections={s: dict(sorted(values[s].items())) for s in ordered},
        section_layers={s: tuple(declared[s]) for s in ordered},
        key_sources={s: dict(sorted(sources[s].items())) for s in ordered},
        violations=tuple(violations),
    )
