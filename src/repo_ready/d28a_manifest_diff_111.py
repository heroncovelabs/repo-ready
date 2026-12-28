"""Compare two release manifests field by field (variant d28a-111).

Pure standard library with no side effects: :func:`diff_manifests` takes two
mappings from field name to value and returns a :class:`ManifestDiff` listing
the fields that were added, removed or changed in the new manifest.

Rules:

- manifest keys must be strings that are not blank (``""`` and ``"  "`` are
  rejected); anything else raises :class:`ManifestDiffError`;
- values are compared with ``==`` and are never mutated or copied;
- ``added`` is a field only in ``new``, ``removed`` a field only in ``old``,
  ``changed`` a field in both whose values differ;
- each group is sorted by field name, so the output is deterministic
  regardless of the insertion order of the input mappings.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "FieldChange",
    "ManifestDiff",
    "ManifestDiffError",
    "diff_manifests",
]


class ManifestDiffError(ValueError):
    """Raised when a manifest passed to :func:`diff_manifests` is malformed."""


@dataclass(frozen=True)
class FieldChange:
    """A single field-level change between two manifests.

    ``old`` and ``new`` are ``None`` when the field is absent on that side.
    """

    key: str
    old: Any = None
    new: Any = None

    def __post_init__(self) -> None:
        _check_key(self.key, "FieldChange.key")


@dataclass(frozen=True)
class ManifestDiff:
    """Result of comparing two manifests; every group is sorted by key."""

    added: tuple[FieldChange, ...] = field(default_factory=tuple)
    removed: tuple[FieldChange, ...] = field(default_factory=tuple)
    changed: tuple[FieldChange, ...] = field(default_factory=tuple)

    @property
    def has_changes(self) -> bool:
        """True when at least one field was added, removed or changed."""
        return bool(self.added or self.removed or self.changed)


def _check_key(key: object, where: str) -> None:
    if not isinstance(key, str):
        raise ManifestDiffError(
            f"{where} must be a str, got {type(key).__name__}: {key!r}"
        )
    if not key.strip():
        raise ManifestDiffError(f"{where} must be a non-blank string, got {key!r}")


def _check_manifest(manifest: object, name: str) -> Mapping[str, Any]:
    if not isinstance(manifest, Mapping):
        raise ManifestDiffError(
            f"{name} manifest must be a mapping, got {type(manifest).__name__}"
        )
    for key in manifest:
        _check_key(key, f"{name} manifest key")
    return manifest


def diff_manifests(
    old: Mapping[str, Any], new: Mapping[str, Any]
) -> ManifestDiff:
    """Return the fields added, removed or changed going from ``old`` to ``new``.

    Raises :class:`ManifestDiffError` if either argument is not a mapping or
    has a key that is not a non-blank string.
    """
    old_m = _check_manifest(old, "old")
    new_m = _check_manifest(new, "new")

    added: list[FieldChange] = []
    removed: list[FieldChange] = []
    changed: list[FieldChange] = []
    for key in sorted(set(old_m) | set(new_m)):
        if key not in old_m:
            added.append(FieldChange(key=key, new=new_m[key]))
        elif key not in new_m:
            removed.append(FieldChange(key=key, old=old_m[key]))
        elif old_m[key] != new_m[key]:
            changed.append(FieldChange(key=key, old=old_m[key], new=new_m[key]))

    return ManifestDiff(
        added=tuple(added),
        removed=tuple(removed),
        changed=tuple(changed),
    )
