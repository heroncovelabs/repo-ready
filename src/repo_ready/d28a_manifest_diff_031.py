"""Compare two release manifests field by field (variant d28a-031).

A manifest is a mapping from non-empty string field names to JSON-like values.
:func:`diff_manifests` reports, for each top-level field, whether it was
``added`` (present only in the ``after`` manifest), ``removed`` (present only in
the ``before`` manifest) or ``changed`` (present in both with unequal values).
Unchanged fields are not reported.

The output is deterministic: every category is sorted by field name, and
:attr:`ManifestDiff.entries` lists all entries sorted by field name, with ties
broken by kind in the order ``added``, ``removed``, ``changed``.

The module is pure: it uses only the standard library, never mutates its
inputs and performs no I/O.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

FieldChangeKind = Literal["added", "removed", "changed"]

_KIND_ORDER: dict[str, int] = {"added": 0, "removed": 1, "changed": 2}


@dataclass(frozen=True)
class FieldChange:
    """A single manifest field that differs between two manifests.

    ``before`` is ``None`` for ``added`` fields and ``after`` is ``None`` for
    ``removed`` fields. For ``changed`` fields both values are set.
    """

    name: str
    kind: FieldChangeKind
    before: Any = None
    after: Any = None


@dataclass(frozen=True)
class ManifestDiff:
    """The result of comparing two manifests.

    Each tuple is sorted by field name.
    """

    added: tuple[FieldChange, ...] = field(default=())
    removed: tuple[FieldChange, ...] = field(default=())
    changed: tuple[FieldChange, ...] = field(default=())

    @property
    def entries(self) -> tuple[FieldChange, ...]:
        """All entries, sorted by field name then kind (added, removed, changed)."""
        return tuple(
            sorted(
                self.added + self.removed + self.changed,
                key=lambda e: (e.name, _KIND_ORDER[e.kind]),
            )
        )

    @property
    def is_empty(self) -> bool:
        """True when the two manifests carry the same fields and values."""
        return not (self.added or self.removed or self.changed)


def _validate_manifest(label: str, manifest: object) -> Mapping[str, Any]:
    if not isinstance(manifest, Mapping):
        raise TypeError(
            f"{label} manifest must be a mapping, got {type(manifest).__name__}"
        )
    for key in manifest:
        if not isinstance(key, str):
            raise TypeError(
                f"{label} manifest field names must be str, "
                f"got {type(key).__name__} ({key!r})"
            )
        if not key.strip():
            raise ValueError(f"{label} manifest contains an empty field name")
    return manifest


def _same_value(a: Any, b: Any) -> bool:
    if a is b:
        return True
    # NaN is the only value not equal to itself; treat two NaNs as unchanged.
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
    return bool(a == b)


def diff_manifests(before: object, after: object) -> ManifestDiff:
    """Compare two manifests and return their field-level differences.

    Raises:
        TypeError: if either manifest is not a mapping, or a field name is not
            a string.
        ValueError: if a field name is empty or whitespace-only.
    """
    before_map = _validate_manifest("before", before)
    after_map = _validate_manifest("after", after)

    added: list[FieldChange] = []
    removed: list[FieldChange] = []
    changed: list[FieldChange] = []

    for name in sorted(set(before_map) | set(after_map)):
        in_before = name in before_map
        in_after = name in after_map
        if in_before and in_after:
            old, new = before_map[name], after_map[name]
            if not _same_value(old, new):
                changed.append(FieldChange(name, "changed", old, new))
        elif in_after:
            added.append(FieldChange(name, "added", None, after_map[name]))
        else:
            removed.append(FieldChange(name, "removed", before_map[name], None))

    return ManifestDiff(
        added=tuple(added),
        removed=tuple(removed),
        changed=tuple(changed),
    )


__all__ = [
    "FieldChange",
    "FieldChangeKind",
    "ManifestDiff",
    "diff_manifests",
]
