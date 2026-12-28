"""Deterministic diff of two release manifest dicts (variant d28a-181).

Top-level keys are compared; each difference yields one :class:`FieldChange`
sorted by field name.  Inputs are validated strictly and never mutated.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

ChangeKind = Literal["added", "removed", "changed"]


class ManifestDiffError(ValueError):
    """Raised when a manifest is malformed."""


@dataclass(frozen=True)
class FieldChange:
    """One differing field. ``before`` is None if added, ``after`` None if removed."""

    field: str
    kind: ChangeKind
    before: Any = None
    after: Any = None


def _validate(manifest: object, label: str) -> Mapping[str, Any]:
    if not isinstance(manifest, Mapping):
        raise ManifestDiffError(f"{label} manifest must be a mapping, got {type(manifest).__name__}")
    for key in manifest:
        if not isinstance(key, str):
            raise ManifestDiffError(
                f"{label} manifest keys must be strings, got {type(key).__name__}: {key!r}"
            )
        if not key.strip():
            raise ManifestDiffError(f"{label} manifest contains an empty field name")
    return manifest


def _same(a: Any, b: Any) -> bool:
    # bool/int must not compare equal (True == 1) and 1 vs 1.0 differ in type.
    if type(a) is not type(b):
        return False
    if isinstance(a, Mapping):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return bool(a == b)


def diff_manifests(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[FieldChange]:
    """Return added/removed/changed fields sorted by field name."""
    old = _validate(before, "before")
    new = _validate(after, "after")
    changes: list[FieldChange] = []
    for key in sorted(set(old) | set(new)):
        if key not in old:
            changes.append(FieldChange(key, "added", None, new[key]))
        elif key not in new:
            changes.append(FieldChange(key, "removed", old[key], None))
        elif not _same(old[key], new[key]):
            changes.append(FieldChange(key, "changed", old[key], new[key]))
    return changes
