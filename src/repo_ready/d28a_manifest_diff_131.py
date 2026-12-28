"""Compare two release manifest mappings field by field (variant d28a-131).

A manifest is a mapping from non-empty string field names to JSON-like values
(``str``, ``int``, ``float`` (finite only), ``bool``, ``None``, and lists or
string-keyed mappings of those).  :func:`diff_manifests` reports every field
that was added, removed or changed between a *before* and an *after* manifest.

The result is deterministic: entries are sorted by field name, and each field
appears at most once.  Values are compared by both type and value, so ``1``
and ``True`` (or ``1`` and ``1.0``) are reported as changed.  The module is
pure: it performs no I/O, keeps no state, and only uses the standard library.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, TypeAlias

__all__ = [
    "FieldStatus",
    "FieldChange",
    "ManifestDiff",
    "ManifestDiffError",
    "diff_manifests",
]

FieldStatus: TypeAlias = Literal["added", "removed", "changed"]
JsonValue: TypeAlias = (
    str | int | float | bool | None | Sequence["JsonValue"] | Mapping[str, "JsonValue"]
)

_STATUSES: tuple[FieldStatus, ...] = ("added", "removed", "changed")


class ManifestDiffError(ValueError):
    """Raised when a manifest or one of its fields is malformed."""


@dataclass(frozen=True)
class FieldChange:
    """One field-level difference between two manifests.

    ``before`` is ``None`` for ``added`` fields and ``after`` is ``None`` for
    ``removed`` fields.  Note that a field explicitly set to ``None`` is still
    distinguished through ``status``.
    """

    name: str
    status: FieldStatus
    before: JsonValue = None
    after: JsonValue = None


@dataclass(frozen=True)
class ManifestDiff:
    """The full, deterministically ordered result of a manifest comparison."""

    changes: tuple[FieldChange, ...] = field(default=())

    @property
    def added(self) -> tuple[FieldChange, ...]:
        return tuple(c for c in self.changes if c.status == "added")

    @property
    def removed(self) -> tuple[FieldChange, ...]:
        return tuple(c for c in self.changes if c.status == "removed")

    @property
    def changed(self) -> tuple[FieldChange, ...]:
        return tuple(c for c in self.changes if c.status == "changed")

    @property
    def is_empty(self) -> bool:
        return not self.changes


def diff_manifests(
    before: Mapping[str, JsonValue], after: Mapping[str, JsonValue]
) -> ManifestDiff:
    """Compare two release manifests and return their field differences.

    Both arguments must be mappings with non-empty string keys and JSON-like
    values; anything else raises :class:`ManifestDiffError`.  Two empty
    manifests produce an empty diff.
    """
    _validate_manifest(before, "before")
    _validate_manifest(after, "after")

    changes: list[FieldChange] = []
    for name in sorted(set(before) | set(after)):
        in_before = name in before
        in_after = name in after
        if in_before and in_after:
            b, a = before[name], after[name]
            if not _same(b, a):
                changes.append(FieldChange(name, "changed", b, a))
        elif in_after:
            changes.append(FieldChange(name, "added", None, after[name]))
        else:
            changes.append(FieldChange(name, "removed", before[name], None))
    return ManifestDiff(changes=tuple(changes))


def _validate_manifest(manifest: object, label: str) -> None:
    if not isinstance(manifest, Mapping):
        raise ManifestDiffError(
            f"{label} manifest must be a mapping, got {type(manifest).__name__}"
        )
    for key, value in manifest.items():
        if not isinstance(key, str):
            raise ManifestDiffError(
                f"{label} manifest keys must be strings, got {type(key).__name__}"
            )
        if not key.strip():
            raise ManifestDiffError(f"{label} manifest keys must be non-empty")
        _validate_value(value, f"{label}[{key!r}]")


def _validate_value(value: object, where: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ManifestDiffError(f"{where} must be a finite number, got {value!r}")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ManifestDiffError(
                    f"{where} nested mapping keys must be strings, "
                    f"got {type(key).__name__}"
                )
            _validate_value(item, f"{where}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_value(item, f"{where}[{index}]")
        return
    raise ManifestDiffError(
        f"{where} has unsupported type {type(value).__name__}"
    )


def _same(left: object, right: object) -> bool:
    """Equality that also requires matching types at every level."""
    if type(left) is not type(right):
        return False
    if isinstance(left, Mapping):
        assert isinstance(right, Mapping)
        if set(left) != set(right):
            return False
        return all(_same(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        assert isinstance(right, (list, tuple))
        return len(left) == len(right) and all(
            _same(x, y) for x, y in zip(left, right)
        )
    return left == right
