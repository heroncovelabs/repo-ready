"""Compare two release manifests and report added, removed and changed fields.

Pure standard library, no I/O and no side effects.  :func:`manifest_diff`
takes two mappings of field name to value (``old`` and ``new``) and returns a
:class:`ManifestDiff` with three tuples of :class:`FieldChange` entries:

- ``added``: fields present only in ``new``;
- ``removed``: fields present only in ``old``;
- ``changed``: fields present in both whose values differ (``==``).

Field names must be non-empty strings without surrounding whitespace; any
other key, or a non-mapping input, raises :class:`ManifestDiffError`.  Each
category is sorted by field name, so the output is deterministic regardless
of the insertion order of the input mappings.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = [
    "FieldChange",
    "ManifestDiff",
    "ManifestDiffError",
    "manifest_diff",
]

ChangeKind = Literal["added", "removed", "changed"]


class ManifestDiffError(ValueError):
    """Raised when a manifest passed to :func:`manifest_diff` is malformed."""


@dataclass(frozen=True)
class FieldChange:
    """A single field-level difference between two manifests.

    ``before`` is the old value (``None`` when the field was added) and
    ``after`` is the new value (``None`` when the field was removed).
    """

    kind: ChangeKind
    name: str
    before: Any = None
    after: Any = None


@dataclass(frozen=True)
class ManifestDiff:
    """Result of comparing two manifests; every tuple is sorted by field name."""

    added: tuple[FieldChange, ...] = field(default_factory=tuple)
    removed: tuple[FieldChange, ...] = field(default_factory=tuple)
    changed: tuple[FieldChange, ...] = field(default_factory=tuple)

    @property
    def has_changes(self) -> bool:
        """True when at least one field was added, removed or changed."""
        return bool(self.added or self.removed or self.changed)

    def entries(self) -> tuple[FieldChange, ...]:
        """All changes in the order added, removed, changed (each by name)."""
        return self.added + self.removed + self.changed


def _validate_manifest(manifest: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(manifest, Mapping):
        raise ManifestDiffError(
            f"{label} manifest must be a mapping, got {type(manifest).__name__}"
        )
    for key in manifest:
        if not isinstance(key, str):
            raise ManifestDiffError(
                f"{label} manifest has a non-string field name: {key!r}"
            )
        if not key:
            raise ManifestDiffError(f"{label} manifest has an empty field name")
        if key != key.strip():
            raise ManifestDiffError(
                f"{label} manifest field name has surrounding whitespace: {key!r}"
            )
    return manifest


def manifest_diff(old: Mapping[str, Any], new: Mapping[str, Any]) -> ManifestDiff:
    """Compare ``old`` and ``new`` manifests and return the field-level diff.

    Two empty manifests yield an empty diff.  Raises :class:`ManifestDiffError`
    if either argument is not a mapping or has an invalid field name.
    """
    old_map = _validate_manifest(old, "old")
    new_map = _validate_manifest(new, "new")

    added: list[FieldChange] = []
    removed: list[FieldChange] = []
    changed: list[FieldChange] = []
    for name in sorted(set(old_map) | set(new_map)):
        in_old = name in old_map
        in_new = name in new_map
        if in_old and in_new:
            before, after = old_map[name], new_map[name]
            if before != after:
                changed.append(FieldChange("changed", name, before, after))
        elif in_new:
            added.append(FieldChange("added", name, None, new_map[name]))
        else:
            removed.append(FieldChange("removed", name, old_map[name], None))

    return ManifestDiff(
        added=tuple(added),
        removed=tuple(removed),
        changed=tuple(changed),
    )
