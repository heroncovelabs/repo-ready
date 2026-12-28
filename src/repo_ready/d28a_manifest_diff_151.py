"""Field-level diffs of release manifests (variant d28a-151).

A release manifest is a JSON-like mapping: string keys whose values are
``None``, ``bool``, ``int``, ``float``, ``str``, lists of such values or nested
mappings.  :func:`diff_manifests` compares two manifests and returns one
:class:`FieldChange` per field that was added, removed or changed.

Nested mappings present on both sides are compared field by field, so a change
deep inside a manifest is reported at its own path.  Any other value (including
lists and mappings that exist on only one side) is compared as a whole.  Values
are compared strictly: ``1``, ``1.0`` and ``True`` are all different.

Both manifests are validated in full before comparing, so a malformed field is
reported even when it is unchanged.  Results are sorted by path and never depend
on the insertion order of the inputs.  Inputs are never modified.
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

    ``path`` holds the keys leading from the manifest root to the field.
    ``before`` is ``None`` for added fields and ``after`` is ``None`` for
    removed ones; use ``kind`` rather than these values to tell them apart,
    since ``None`` is also a valid field value.
    """

    path: tuple[str, ...]
    kind: ChangeKind
    before: object
    after: object

    @property
    def dotted_path(self) -> str:
        """The path joined with ``.``, for display."""
        return ".".join(self.path)


def diff_manifests(before: Mapping[str, object], after: Mapping[str, object]) -> list[FieldChange]:
    """Return the field changes from ``before`` to ``after``, sorted by path.

    Raises ``TypeError`` if either manifest is not a mapping or holds a value
    of an unsupported type, and ``ValueError`` if a key is not a non-empty
    string or a float is NaN or infinite.  Error messages name the offending
    manifest and field path.
    """
    _validate_manifest(before, "before")
    _validate_manifest(after, "after")
    changes: list[FieldChange] = []
    _diff_mappings(before, after, (), changes)
    return changes


def _validate_manifest(manifest: object, label: str) -> None:
    if not isinstance(manifest, Mapping):
        raise TypeError(f"{label} manifest must be a mapping, got {type(manifest).__name__}")
    _validate_mapping(manifest, label, ())


def _validate_mapping(mapping: Mapping[object, object], label: str, path: tuple[str, ...]) -> None:
    for key, value in mapping.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(
                f"{label} manifest has invalid key {key!r} at {_describe(path)}: "
                "keys must be non-empty strings"
            )
        _validate_value(value, label, path + (key,))


def _validate_value(value: object, label: str, path: tuple[str, ...]) -> None:
    if isinstance(value, Mapping):
        _validate_mapping(value, label, path)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate_value(item, label, path + (f"[{index}]",))
    elif not isinstance(value, _SCALAR_TYPES):
        raise TypeError(f"{label} manifest has unsupported {type(value).__name__} value at {_describe(path)}")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{label} manifest has non-finite float {value!r} at {_describe(path)}")


def _describe(path: tuple[str, ...]) -> str:
    return ".".join(path) if path else "<root>"


def _diff_mappings(
    before: Mapping[str, object],
    after: Mapping[str, object],
    prefix: tuple[str, ...],
    changes: list[FieldChange],
) -> None:
    for key in sorted(before.keys() | after.keys()):
        path = prefix + (key,)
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
    """Strict equality that also distinguishes ``bool``, ``int`` and ``float``."""
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right
