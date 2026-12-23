"""Merge layered INI configuration dictionaries with section provenance.

``merge_ini_layers(layers, locked_keys=...)`` merges :class:`IniLayer` objects,
each holding a ``{section: {key: value}}`` mapping.  Layers are given in
precedence order: a later layer overrides an earlier one.  The result records
which layers declared every section, which layer supplied every effective value
and which layers were overridden.

A ``(section, key)`` pair listed in ``locked_keys`` may be set by the first layer
that declares it, but not changed afterwards.  A later, different value is not
applied and is reported as an :class:`OverrideViolation`.  Repeating the locked
value is not an override.

Section and key names are compared exactly (case-sensitively), and ``DEFAULT``
is an ordinary section whose keys are not inherited by other sections.

The result is deterministic: sections and keys are sorted, layer names follow
precedence order, and the order of the input mappings has no effect.

Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "IniLayer",
    "MergeResult",
    "MergedEntry",
    "MergedSection",
    "OverrideViolation",
    "merge_ini_layers",
]


@dataclass(frozen=True)
class IniLayer:
    """One named configuration layer, such as ``"defaults"`` or ``"local"``."""

    name: str
    sections: Mapping[str, Mapping[str, str]]


@dataclass(frozen=True)
class MergedEntry:
    """The effective value of one key.

    ``source`` is the layer that supplied ``value``.  ``overridden`` lists, in
    precedence order, the layers whose different values were replaced; rejected
    attempts on locked keys are not included.
    """

    key: str
    value: str
    source: str
    overridden: tuple[str, ...] = ()


@dataclass(frozen=True)
class MergedSection:
    """One merged section.

    ``layers`` names every layer that declared the section, including layers
    that declared it empty or only attempted a rejected override.
    """

    name: str
    layers: tuple[str, ...]
    entries: tuple[MergedEntry, ...]


@dataclass(frozen=True)
class OverrideViolation:
    """A rejected attempt to change a locked key."""

    section: str
    key: str
    source: str
    attempted_by: str
    kept_value: str
    rejected_value: str


@dataclass(frozen=True)
class MergeResult:
    """Merged sections plus every disallowed override.

    Violations are ordered by section, key and then layer precedence.
    """

    sections: tuple[MergedSection, ...]
    violations: tuple[OverrideViolation, ...]

    @property
    def ok(self) -> bool:
        """Whether the merge produced no violations."""
        return not self.violations

    def as_dict(self) -> dict[str, dict[str, str]]:
        """Return the effective configuration as a new ``{section: {key: value}}``."""
        return {
            section.name: {entry.key: entry.value for entry in section.entries}
            for section in self.sections
        }


def merge_ini_layers(
    layers: Iterable[IniLayer],
    *,
    locked_keys: Iterable[tuple[str, str]] = (),
) -> MergeResult:
    """Merge ``layers`` from lowest to highest precedence.

    Neither argument is modified.  No layers give an empty result.

    Raises :class:`TypeError` for wrongly typed input (values must be strings)
    and :class:`ValueError` for empty names, duplicate layer names or a locked
    key that is not a two-item tuple.
    """
    locked = _read_locked_keys(locked_keys)
    ordered = _read_layers(layers)

    declared: dict[str, list[str]] = {}
    entries: dict[str, dict[str, MergedEntry]] = {}
    violations: list[OverrideViolation] = []

    for layer in ordered:
        for section, options in layer.sections.items():
            declared.setdefault(section, []).append(layer.name)
            merged = entries.setdefault(section, {})
            for key, value in options.items():
                current = merged.get(key)
                if current is None:
                    merged[key] = MergedEntry(key, value, layer.name)
                elif current.value == value:
                    continue
                elif (section, key) in locked:
                    violations.append(
                        OverrideViolation(
                            section=section,
                            key=key,
                            source=current.source,
                            attempted_by=layer.name,
                            kept_value=current.value,
                            rejected_value=value,
                        )
                    )
                else:
                    merged[key] = MergedEntry(
                        key, value, layer.name, (*current.overridden, current.source)
                    )

    # Stable sort: violations of one key stay in layer precedence order.
    violations.sort(key=lambda item: (item.section, item.key))
    return MergeResult(
        sections=tuple(
            MergedSection(
                name=section,
                layers=tuple(declared[section]),
                entries=tuple(entries[section][key] for key in sorted(entries[section])),
            )
            for section in sorted(declared)
        ),
        violations=tuple(violations),
    )


def _require_name(value: object, what: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string, got {type(value).__name__}")
    if not value:
        raise ValueError(f"{what} must not be empty")


def _read_locked_keys(locked_keys: object) -> frozenset[tuple[str, str]]:
    if isinstance(locked_keys, (str, bytes, Mapping)) or not isinstance(
        locked_keys, Iterable
    ):
        raise TypeError("locked_keys must be an iterable of (section, key) tuples")
    result: set[tuple[str, str]] = set()
    for item in locked_keys:
        if not isinstance(item, tuple):
            raise TypeError("each locked key must be a (section, key) tuple")
        if len(item) != 2:
            raise ValueError("each locked key must be a (section, key) tuple")
        section, key = item
        _require_name(section, "locked section name")
        _require_name(key, "locked key name")
        result.add((section, key))
    return frozenset(result)


def _read_layers(layers: object) -> list[IniLayer]:
    # A set or mapping has no meaningful precedence order.
    if isinstance(layers, (str, bytes, Mapping, set, frozenset)) or not isinstance(
        layers, Iterable
    ):
        raise TypeError("layers must be an ordered iterable of IniLayer objects")
    result: list[IniLayer] = []
    names: set[str] = set()
    for layer in layers:
        if not isinstance(layer, IniLayer):
            raise TypeError("layers must contain only IniLayer objects")
        _require_name(layer.name, "layer name")
        if layer.name in names:
            raise ValueError(f"duplicate layer name: {layer.name!r}")
        names.add(layer.name)
        _validate_sections(layer)
        result.append(layer)
    return result


def _validate_sections(layer: IniLayer) -> None:
    where = f"layer {layer.name!r}"
    if not isinstance(layer.sections, Mapping):
        raise TypeError(f"{where}: sections must be a mapping")
    for section, options in layer.sections.items():
        _require_name(section, f"{where}: section name")
        if not isinstance(options, Mapping):
            raise TypeError(f"{where}: section {section!r} must be a mapping")
        for key, value in options.items():
            _require_name(key, f"{where}: key name in section {section!r}")
            if not isinstance(value, str):
                raise TypeError(
                    f"{where}: value of {section!r}.{key!r} must be a string, "
                    f"got {type(value).__name__}"
                )
