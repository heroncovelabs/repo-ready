"""Deterministic comparison of two release manifests (variant d28a-021).

A manifest is a mapping from non-empty string field names to JSON-like values
(``str``, ``int``, ``float`` (finite), ``bool``, ``None``, lists/tuples and
string-keyed mappings of the same kinds).  :func:`diff_manifests` returns one
:class:`FieldChange` per field that was added, removed or whose value changed,
sorted by field name so that the output is byte-for-byte reproducible.

The module is standard-library only and has no side effects: inputs are never
mutated and nothing is read from or written to the environment.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, Union

__all__ = [
    "MAX_NESTING_DEPTH",
    "ChangeKind",
    "FieldChange",
    "ManifestDiff",
    "diff_manifests",
    "validate_manifest",
]

ChangeKind = Literal["added", "removed", "changed"]

#: Maximum nesting depth of list/mapping values; deeper or cyclic values are rejected.
MAX_NESTING_DEPTH = 16

JsonLike = Union[str, int, float, bool, None, list, tuple, Mapping]


@dataclass(frozen=True)
class FieldChange:
    """A single field-level difference between two manifests.

    ``before`` is ``None`` when the field was added and ``after`` is ``None``
    when it was removed; ``kind`` disambiguates the case where a field exists
    with an actual ``None`` value on one side.
    """

    name: str
    kind: ChangeKind
    before: object = None
    after: object = None

    def as_dict(self) -> dict[str, object]:
        """Return a plain ``dict`` representation with stable keys."""
        return {
            "name": self.name,
            "kind": self.kind,
            "before": self.before,
            "after": self.after,
        }


@dataclass(frozen=True)
class ManifestDiff:
    """The ordered result of comparing two manifests."""

    changes: tuple[FieldChange, ...] = field(default_factory=tuple)

    @property
    def added(self) -> tuple[FieldChange, ...]:
        return tuple(c for c in self.changes if c.kind == "added")

    @property
    def removed(self) -> tuple[FieldChange, ...]:
        return tuple(c for c in self.changes if c.kind == "removed")

    @property
    def changed(self) -> tuple[FieldChange, ...]:
        return tuple(c for c in self.changes if c.kind == "changed")

    @property
    def is_empty(self) -> bool:
        return not self.changes


def validate_manifest(manifest: object, *, label: str = "manifest") -> Mapping[str, object]:
    """Validate a manifest and return it unchanged.

    Raises ``TypeError`` if the manifest or a value has an unsupported type and
    ``ValueError`` if a field name is empty, a float is NaN or infinite, or
    nesting exceeds :data:`MAX_NESTING_DEPTH`.
    """
    if not isinstance(manifest, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(manifest).__name__}")
    for key, value in manifest.items():
        if not isinstance(key, str):
            raise TypeError(
                f"{label} field names must be str, got {type(key).__name__}: {key!r}"
            )
        if not key:
            raise ValueError(f"{label} field names must be non-empty strings")
        _validate_value(value, f"{label}[{key!r}]", depth=1)
    return manifest


def _validate_value(value: object, where: str, depth: int) -> None:
    if depth > MAX_NESTING_DEPTH:
        raise ValueError(f"{where} exceeds maximum nesting depth {MAX_NESTING_DEPTH}")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where} must be a finite float, got {value!r}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_value(item, f"{where}[{index}]", depth + 1)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"{where} nested keys must be str, got {type(key).__name__}: {key!r}"
                )
            _validate_value(item, f"{where}[{key!r}]", depth + 1)
        return
    raise TypeError(f"{where} has unsupported type {type(value).__name__}")


def _canonical(value: object) -> object:
    """Return a comparable form of a validated value.

    Lists and tuples compare equal (both are sequences in a manifest), and
    booleans are kept distinct from integers so that ``True`` -> ``1`` is a change.
    """
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (list, tuple)):
        return ("seq", tuple(_canonical(item) for item in value))
    if isinstance(value, Mapping):
        return ("map", tuple(sorted((k, _canonical(v)) for k, v in value.items())))
    return ("scalar", value)


def diff_manifests(
    before: Mapping[str, object], after: Mapping[str, object]
) -> ManifestDiff:
    """Compare two manifests field by field.

    Fields present only in ``before`` are ``removed``, fields present only in
    ``after`` are ``added``, and fields present in both whose values are not
    equal are ``changed``.  Equal fields produce no entry.  Changes are sorted
    by field name.  Inputs are validated with :func:`validate_manifest` first.
    """
    old = validate_manifest(before, label="before")
    new = validate_manifest(after, label="after")
    changes: list[FieldChange] = []
    for name in sorted(old.keys() | new.keys()):
        if name not in new:
            changes.append(FieldChange(name, "removed", before=old[name]))
        elif name not in old:
            changes.append(FieldChange(name, "added", after=new[name]))
        elif _canonical(old[name]) != _canonical(new[name]):
            changes.append(
                FieldChange(name, "changed", before=old[name], after=new[name])
            )
    return ManifestDiff(changes=tuple(changes))
