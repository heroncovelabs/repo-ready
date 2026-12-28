"""Field-level diffs of release manifest dicts (variant d28a-051).

A release manifest is a JSON-like mapping: string keys, with values that are
``None``, ``bool``, ``int``, finite ``float``, ``str``, lists of such values or
nested mappings of the same shape.  :func:`diff_manifests` compares two
manifests and returns one :class:`FieldChange` per field that was added,
removed or changed.  Nested mappings are walked so each change names the full
key path of the leaf that differs; lists are compared as whole values.

Output is sorted by key path, so it never depends on dict insertion order.
Values of different types are always reported as changed, even where Python
considers them equal (``1``, ``1.0`` and ``True``).  Malformed input raises
``TypeError`` or ``ValueError`` naming the offending path; inputs are never
modified.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

ChangeKind = Literal["added", "removed", "changed"]

_SCALAR_TYPES = (type(None), bool, int, float, str)


@dataclass(frozen=True)
class FieldChange:
    """A single manifest field that differs between two manifests.

    ``path`` holds the keys from the manifest root to the field.  ``before`` is
    ``None`` for added fields and ``after`` is ``None`` for removed ones; use
    ``kind`` rather than these values to tell the cases apart, since a field
    may legitimately hold ``None``.
    """

    path: tuple[str, ...]
    kind: ChangeKind
    before: object
    after: object

    @property
    def dotted_path(self) -> str:
        """The key path joined with ``.``, for display."""
        return ".".join(self.path)


def diff_manifests(before: Mapping[str, object], after: Mapping[str, object]) -> list[FieldChange]:
    """Diff two release manifests, returning changes sorted by key path.

    A field present only in ``after`` is ``added``, one present only in
    ``before`` is ``removed`` and one whose value differs is ``changed``.  When
    a field is a mapping on both sides its children are compared instead; when
    it is a mapping on one side only, the whole value is reported as changed.

    Raises ``TypeError`` if either manifest is not a mapping, or holds a key
    that is not a string or a value of an unsupported type, and ``ValueError``
    for empty keys or non-finite floats.
    """
    _validate_manifest(before, "before")
    _validate_manifest(after, "after")
    changes: list[FieldChange] = []
    _diff_mappings(before, after, (), changes)
    return sorted(changes, key=lambda change: change.path)


def _validate_manifest(manifest: object, label: str) -> None:
    if not isinstance(manifest, Mapping):
        raise TypeError(f"{label} manifest must be a mapping, got {type(manifest).__name__}")
    _validate_mapping(manifest, label)


def _validate_mapping(mapping: Mapping[object, object], where: str) -> None:
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise TypeError(f"{where}: keys must be strings, got {type(key).__name__} {key!r}")
        if not key.strip():
            raise ValueError(f"{where}: keys must be non-empty strings, got {key!r}")
        _validate_value(value, f"{where}.{key}")


def _validate_value(value: object, where: str) -> None:
    if isinstance(value, Mapping):
        _validate_mapping(value, where)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate_value(item, f"{where}[{index}]")
    elif not isinstance(value, _SCALAR_TYPES):
        raise TypeError(f"{where}: unsupported value type {type(value).__name__}")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{where}: floats must be finite, got {value!r}")


def _diff_mappings(
    before: Mapping[str, object],
    after: Mapping[str, object],
    prefix: tuple[str, ...],
    changes: list[FieldChange],
) -> None:
    for key in before.keys() | after.keys():
        path = (*prefix, key)
        if key not in after:
            changes.append(FieldChange(path, "removed", before[key], None))
        elif key not in before:
            changes.append(FieldChange(path, "added", None, after[key]))
        else:
            old, new = before[key], after[key]
            if isinstance(old, Mapping) and isinstance(new, Mapping):
                _diff_mappings(old, new, path, changes)
            elif not _same(old, new):
                changes.append(FieldChange(path, "changed", old, new))


def _same(left: object, right: object) -> bool:
    """Compare validated values, treating differing types as unequal."""
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right
