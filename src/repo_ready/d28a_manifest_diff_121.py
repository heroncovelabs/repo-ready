"""Release manifest diff (variant d28a-121).

``diff_manifests`` compares two release manifests (mappings of field name to
value) and reports which fields were added, removed or changed.  Every entry
list is sorted by field name, so identical input always yields identical
output.

Manifests must be ``Mapping`` objects whose keys are non-empty strings.
Values must be JSON-like: ``str``, ``int``, finite ``float``, ``bool``,
``None``, or lists/tuples/mappings of such values (mapping keys follow the
same rules as manifest keys).  Anything else raises :class:`ManifestDiffError`
naming the offending path; offending values are never echoed back.

The module uses only the standard library and has no side effects.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Union

__all__ = [
    "ChangeKind",
    "FieldChange",
    "ManifestDiff",
    "ManifestDiffError",
    "diff_manifests",
]

ChangeKind = Literal["added", "removed", "changed"]
JsonValue = Union[str, int, float, bool, None, list, tuple, Mapping]

_MAX_DEPTH = 32


class ManifestDiffError(ValueError):
    """Raised when a manifest or one of its fields is malformed."""


@dataclass(frozen=True)
class FieldChange:
    """One field-level difference between two manifests.

    ``old`` is ``None`` for ``added`` entries (and ``new`` is ``None`` for
    ``removed`` entries); ``changed`` entries carry both values.  Note that a
    field whose value is literally ``None`` is still reported as present via
    ``kind``.
    """

    key: str
    kind: ChangeKind
    old: Any = None
    new: Any = None


@dataclass(frozen=True)
class ManifestDiff:
    """Result of :func:`diff_manifests`; each tuple is sorted by key."""

    added: tuple[FieldChange, ...] = field(default=())
    removed: tuple[FieldChange, ...] = field(default=())
    changed: tuple[FieldChange, ...] = field(default=())

    @property
    def is_empty(self) -> bool:
        """True when the two manifests carry identical fields."""
        return not (self.added or self.removed or self.changed)

    def entries(self) -> tuple[FieldChange, ...]:
        """All entries in the order added, removed, changed (each sorted)."""
        return self.added + self.removed + self.changed

    def as_dict(self) -> dict[str, list[dict[str, Any]]]:
        """Plain-data form with ``added``/``removed``/``changed`` lists."""
        return {
            "added": [{"key": c.key, "new": c.new} for c in self.added],
            "removed": [{"key": c.key, "old": c.old} for c in self.removed],
            "changed": [
                {"key": c.key, "old": c.old, "new": c.new} for c in self.changed
            ],
        }


def diff_manifests(old: Mapping[str, Any], new: Mapping[str, Any]) -> ManifestDiff:
    """Compare ``old`` and ``new`` manifests field by field.

    Fields only in ``new`` are ``added``, fields only in ``old`` are
    ``removed``, and fields in both with unequal values are ``changed``.
    Raises :class:`ManifestDiffError` if either argument is not a mapping or
    contains a malformed key or value.
    """
    _check_manifest(old, "old")
    _check_manifest(new, "new")

    old_keys = set(old)
    new_keys = set(new)
    added = tuple(
        FieldChange(key=k, kind="added", new=new[k])
        for k in sorted(new_keys - old_keys)
    )
    removed = tuple(
        FieldChange(key=k, kind="removed", old=old[k])
        for k in sorted(old_keys - new_keys)
    )
    changed = tuple(
        FieldChange(key=k, kind="changed", old=old[k], new=new[k])
        for k in sorted(old_keys & new_keys)
        if not _values_equal(old[k], new[k])
    )
    return ManifestDiff(added=added, removed=removed, changed=changed)


def _check_manifest(manifest: object, label: str) -> None:
    if not isinstance(manifest, Mapping):
        raise ManifestDiffError(
            f"{label} manifest must be a mapping, got {type(manifest).__name__}"
        )
    for key, value in manifest.items():
        _check_key(key, label)
        _check_value(value, f"{label}[{key!r}]", 0)


def _check_key(key: object, where: str) -> None:
    if not isinstance(key, str):
        raise ManifestDiffError(
            f"{where} manifest keys must be strings, got {type(key).__name__}"
        )
    if not key.strip():
        raise ManifestDiffError(f"{where} manifest keys must be non-empty")


def _check_value(value: object, path: str, depth: int) -> None:
    if depth > _MAX_DEPTH:
        raise ManifestDiffError(f"{path} is nested deeper than {_MAX_DEPTH} levels")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ManifestDiffError(f"{path} must be a finite number")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_value(item, f"{path}[{index}]", depth + 1)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _check_key(key, path)
            _check_value(item, f"{path}[{key!r}]", depth + 1)
        return
    raise ManifestDiffError(
        f"{path} has unsupported type {type(value).__name__}"
    )


def _values_equal(a: object, b: object) -> bool:
    # ``True == 1`` in Python; keep booleans distinct from integers so that
    # switching a flag between true and 1 is reported as a change.
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a) != set(b):
            return False
        return all(_values_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b))
    return a == b
