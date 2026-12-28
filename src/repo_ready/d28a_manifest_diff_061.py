"""Deterministic field-level diffs of release manifests (variant d28a-061).

A release manifest is a JSON-like mapping: string keys whose values are
``None``, booleans, integers, finite floats, strings, lists of such values or
nested manifests.  :func:`diff_manifests` compares two manifests and returns
one :class:`FieldChange` per field that was added, removed or changed.

Nested mappings present on both sides are compared field by field; any other
value (including lists) is compared as a whole.  Comparison is type-strict, so
``1``, ``1.0`` and ``True`` are all different values.  Changes are sorted by
their key path, so the output is independent of dict insertion order.

Both manifests are validated in full before comparison and a
:class:`ManifestDiffError` naming the offending field is raised for malformed
input.  Inputs are never modified.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

ChangeKind = Literal["added", "removed", "changed"]

_SCALAR_TYPES = (str, int, float, bool, type(None))


class ManifestDiffError(ValueError):
    """Raised when a manifest is not a well-formed JSON-like mapping."""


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
    before: object = None
    after: object = None

    @property
    def field(self) -> str:
        """The dotted form of :attr:`path`, for display."""
        return ".".join(self.path)


def diff_manifests(
    before: Mapping[str, object], after: Mapping[str, object]
) -> list[FieldChange]:
    """Return the field changes turning ``before`` into ``after``, sorted by path.

    Raises :class:`ManifestDiffError` if either manifest is malformed.
    """
    _validate_manifest(before, "before")
    _validate_manifest(after, "after")
    changes: list[FieldChange] = []
    _diff(before, after, (), changes)
    changes.sort(key=lambda change: change.path)
    return changes


def _diff(
    before: Mapping[str, object],
    after: Mapping[str, object],
    prefix: tuple[str, ...],
    changes: list[FieldChange],
) -> None:
    for key in before.keys() | after.keys():
        path = prefix + (key,)
        if key not in after:
            changes.append(FieldChange(path, "removed", before=before[key]))
        elif key not in before:
            changes.append(FieldChange(path, "added", after=after[key]))
        else:
            old, new = before[key], after[key]
            if isinstance(old, Mapping) and isinstance(new, Mapping):
                _diff(old, new, path, changes)
            elif not _same(old, new):
                changes.append(FieldChange(path, "changed", before=old, after=new))


def _same(left: object, right: object) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(map(_same, left, right))
    if isinstance(left, Mapping):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    return left == right


def _validate_manifest(value: object, name: str) -> None:
    if not isinstance(value, Mapping):
        raise ManifestDiffError(
            f"{name}: manifest must be a mapping, got {type(value).__name__}"
        )
    _validate(value, name)


def _validate(value: object, where: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ManifestDiffError(
                    f"{where}: field names must be strings, got {type(key).__name__} {key!r}"
                )
            if not key:
                raise ManifestDiffError(f"{where}: field names must not be empty")
            _validate(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate(item, f"{where}[{index}]")
    elif not isinstance(value, _SCALAR_TYPES):
        raise ManifestDiffError(f"{where}: unsupported value type {type(value).__name__}")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ManifestDiffError(f"{where}: float values must be finite, got {value!r}")
