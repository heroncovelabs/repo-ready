"""Deterministic field-level diffs of release manifests (variant d28a-141).

A release manifest is a mapping of string keys to JSON-like values: ``None``,
``bool``, ``int``, finite ``float``, ``str``, lists/tuples of such values, or
nested mappings.  Nested mappings are walked recursively, so every leaf value
is addressed by its key path (``("release", "version")``).  Lists are compared
as whole values and an empty nested mapping is treated as a leaf value.

:func:`diff_manifests` validates both inputs, never mutates them, and returns
one :class:`FieldChange` per path that was added, removed or changed, sorted by
path.  Values are compared strictly by type as well as by value, so ``1``,
``1.0`` and ``True`` are all distinct.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

ChangeKind = Literal["added", "removed", "changed"]
FieldPath = tuple[str, ...]

_SCALAR_TYPES = (type(None), bool, int, float, str)


class ManifestError(ValueError):
    """Raised when a manifest is not a well-formed mapping of JSON-like values."""


@dataclass(frozen=True)
class FieldChange:
    """A single manifest field that differs between two manifests.

    ``before`` is ``None`` for added fields and ``after`` is ``None`` for
    removed ones; use ``kind`` rather than those values to tell them apart,
    since ``None`` is also a valid field value.
    """

    path: FieldPath
    kind: ChangeKind
    before: object
    after: object

    @property
    def field(self) -> str:
        """The key path joined with ``.``, for display."""
        return ".".join(self.path)


@dataclass(frozen=True)
class ManifestDiff:
    """All field changes between two manifests, each tuple sorted by path."""

    added: tuple[FieldChange, ...]
    removed: tuple[FieldChange, ...]
    changed: tuple[FieldChange, ...]

    @property
    def entries(self) -> tuple[FieldChange, ...]:
        """Every change, sorted by path."""
        return tuple(sorted(self.added + self.removed + self.changed, key=lambda c: c.path))

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.changed)


def diff_manifests(before: Mapping[str, object], after: Mapping[str, object]) -> ManifestDiff:
    """Compare two release manifests field by field.

    Raises :class:`ManifestError` if either manifest is not a mapping, has a
    key that is not a non-empty string, or holds an unsupported value (such
    as a set, bytes, or a non-finite float).
    """
    old = _flatten(before, "before")
    new = _flatten(after, "after")
    added: list[FieldChange] = []
    removed: list[FieldChange] = []
    changed: list[FieldChange] = []
    for path in sorted(old.keys() | new.keys()):
        if path not in old:
            added.append(FieldChange(path, "added", None, new[path]))
        elif path not in new:
            removed.append(FieldChange(path, "removed", old[path], None))
        elif not _same(old[path], new[path]):
            changed.append(FieldChange(path, "changed", old[path], new[path]))
    return ManifestDiff(tuple(added), tuple(removed), tuple(changed))


def _flatten(manifest: object, label: str) -> dict[FieldPath, object]:
    if not isinstance(manifest, Mapping):
        raise ManifestError(f"{label}: manifest must be a mapping, got {type(manifest).__name__}")
    fields: dict[FieldPath, object] = {}
    _collect(manifest, (), label, fields)
    return fields


def _collect(
    mapping: Mapping[object, object],
    prefix: FieldPath,
    label: str,
    fields: dict[FieldPath, object],
) -> None:
    for key, value in mapping.items():
        if not isinstance(key, str) or not key:
            raise ManifestError(
                f"{_location(label, prefix)}: keys must be non-empty strings, got {key!r}"
            )
        path = prefix + (key,)
        if isinstance(value, Mapping) and value:
            _collect(value, path, label, fields)
        else:
            _validate_value(value, _location(label, path))
            fields[path] = value


def _validate_value(value: object, location: str) -> None:
    if isinstance(value, Mapping):
        # Only empty mappings reach here; non-empty ones are flattened.
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            if isinstance(item, Mapping):
                _collect(item, (), f"{location}[{index}]", {})
            else:
                _validate_value(item, f"{location}[{index}]")
        return
    if not isinstance(value, _SCALAR_TYPES):
        raise ManifestError(f"{location}: unsupported value type {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ManifestError(f"{location}: float values must be finite, got {value!r}")


def _location(label: str, path: FieldPath) -> str:
    return ".".join((label, *path))


def _same(left: object, right: object) -> bool:
    """Type-strict equality, so ``1``, ``1.0`` and ``True`` never compare equal."""
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(map(_same, left, right))
    return type(left) is type(right) and left == right
