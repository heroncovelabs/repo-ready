"""Deterministic field-level diff of two release manifests (variant d28a-101).

A release manifest is a mapping from top-level field names to JSON-like values.
:func:`diff_manifests` compares a *before* and an *after* manifest and returns a
:class:`ManifestDiff` holding one :class:`FieldChange` per field that was
``added``, ``removed`` or ``changed``.  Fields that are identical in both
manifests produce no entry.

Guarantees:

* Entries are sorted by field name (code point order), so identical inputs
  always produce identical output regardless of insertion order.
* Inputs are validated strictly; malformed manifests raise
  :class:`ManifestDiffError` (a ``ValueError``) with a message naming the
  offending field or path.
* Values are compared structurally: lists and tuples are equivalent when their
  items are equivalent, and mapping key order does not matter.
* Inputs are never mutated, and the returned values are deep copies, so the
  result has no side effects on the caller's data.

Only the standard library is used.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, Union

__all__ = [
    "MAX_DEPTH",
    "MAX_FIELD_NAME_LENGTH",
    "MAX_FIELDS",
    "FieldChange",
    "FieldChangeKind",
    "JsonValue",
    "ManifestDiff",
    "ManifestDiffError",
    "diff_manifests",
]

FieldChangeKind = Literal["added", "removed", "changed"]
JsonValue = Union[None, bool, int, float, str, list, dict]

MAX_FIELD_NAME_LENGTH = 256
"""Longest accepted top-level field name, in characters."""

MAX_FIELDS = 10_000
"""Largest accepted number of top-level fields in one manifest."""

MAX_DEPTH = 32
"""Deepest accepted nesting of lists and mappings inside one field value."""

_CHANGE_KINDS: tuple[FieldChangeKind, ...] = ("added", "removed", "changed")


class ManifestDiffError(ValueError):
    """Raised when a manifest or one of its values is malformed."""


@dataclass(frozen=True)
class FieldChange:
    """A single top-level manifest field that differs between two manifests.

    ``before`` is ``None`` for ``added`` fields and ``after`` is ``None`` for
    ``removed`` fields.  For ``changed`` fields both values are set and differ.
    """

    field: str
    kind: FieldChangeKind
    before: JsonValue = None
    after: JsonValue = None

    def __post_init__(self) -> None:
        if not isinstance(self.field, str) or not self.field:
            raise ManifestDiffError("field name must be a non-empty string")
        if self.kind not in _CHANGE_KINDS:
            raise ManifestDiffError(
                f"field {self.field!r}: kind must be one of {_CHANGE_KINDS!r}, "
                f"got {self.kind!r}"
            )


@dataclass(frozen=True)
class ManifestDiff:
    """The ordered result of comparing two manifests.

    ``entries`` is sorted by field name.  ``is_empty`` is true when the
    manifests are equivalent.
    """

    entries: tuple[FieldChange, ...] = field(default_factory=tuple)

    @property
    def is_empty(self) -> bool:
        return not self.entries

    def of_kind(self, kind: FieldChangeKind) -> tuple[FieldChange, ...]:
        """Return the entries of one kind, in the same sorted order."""
        if kind not in _CHANGE_KINDS:
            raise ManifestDiffError(
                f"kind must be one of {_CHANGE_KINDS!r}, got {kind!r}"
            )
        return tuple(entry for entry in self.entries if entry.kind == kind)


def diff_manifests(
    before: Mapping[str, object], after: Mapping[str, object]
) -> ManifestDiff:
    """Compare two release manifests field by field.

    Both arguments must be mappings whose keys are non-empty strings of at most
    :data:`MAX_FIELD_NAME_LENGTH` characters, with at most :data:`MAX_FIELDS`
    keys each.  Every value must be JSON-like: ``None``, ``bool``, ``int``,
    finite ``float``, ``str``, or ``list``/``tuple``/``Mapping`` of such values,
    nested no deeper than :data:`MAX_DEPTH`.  Any violation raises
    :class:`ManifestDiffError`.
    """
    old = _validate_manifest(before, "before")
    new = _validate_manifest(after, "after")

    entries: list[FieldChange] = []
    for name in sorted(old.keys() | new.keys()):
        if name not in new:
            entries.append(FieldChange(name, "removed", before=_copy(old[name])))
        elif name not in old:
            entries.append(FieldChange(name, "added", after=_copy(new[name])))
        elif _canonical(old[name]) != _canonical(new[name]):
            entries.append(
                FieldChange(
                    name,
                    "changed",
                    before=_copy(old[name]),
                    after=_copy(new[name]),
                )
            )
    return ManifestDiff(tuple(entries))


def _validate_manifest(manifest: object, label: str) -> dict[str, object]:
    if not isinstance(manifest, Mapping):
        raise ManifestDiffError(
            f"{label} manifest must be a mapping, got {type(manifest).__name__}"
        )
    if len(manifest) > MAX_FIELDS:
        raise ManifestDiffError(
            f"{label} manifest has {len(manifest)} fields; the limit is {MAX_FIELDS}"
        )
    result: dict[str, object] = {}
    for key, value in manifest.items():
        if not isinstance(key, str) or not key:
            raise ManifestDiffError(
                f"{label} manifest keys must be non-empty strings, got {key!r}"
            )
        if len(key) > MAX_FIELD_NAME_LENGTH:
            raise ManifestDiffError(
                f"{label} manifest field name exceeds {MAX_FIELD_NAME_LENGTH} "
                f"characters: {key[:32]!r}..."
            )
        _validate_value(value, f"{label}.{key}", 1)
        result[key] = value
    return result


def _validate_value(value: object, path: str, depth: int) -> None:
    if depth > MAX_DEPTH:
        raise ManifestDiffError(f"{path}: nesting exceeds depth {MAX_DEPTH}")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ManifestDiffError(f"{path}: non-finite float {value!r} is not allowed")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_value(item, f"{path}[{index}]", depth + 1)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ManifestDiffError(
                    f"{path}: nested mapping keys must be strings, got {key!r}"
                )
            _validate_value(item, f"{path}.{key}", depth + 1)
        return
    raise ManifestDiffError(
        f"{path}: unsupported value type {type(value).__name__}"
    )


def _canonical(value: object) -> object:
    """Return a structure that compares equal for structurally equal values."""
    if isinstance(value, (list, tuple)):
        return ("list", tuple(_canonical(item) for item in value))
    if isinstance(value, Mapping):
        return (
            "map",
            tuple(sorted((key, _canonical(item)) for key, item in value.items())),
        )
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return ("num", value)
    return ("scalar", value)


def _copy(value: object) -> JsonValue:
    return copy.deepcopy(value)  # type: ignore[return-value]
