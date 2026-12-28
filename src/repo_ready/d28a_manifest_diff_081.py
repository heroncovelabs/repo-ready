"""Deterministic field-level diff of two release manifest dictionaries.

``diff_manifests(old, new)`` compares two mappings from field name to value and
returns a :class:`ManifestDiff` listing the fields that were ``added`` (present
only in ``new``), ``removed`` (present only in ``old``) and ``changed`` (present
in both with a different value).  Every bucket is sorted by field name, so the
same inputs always produce the same output.

Manifest values must be JSON-like: strings, integers, finite floats, booleans,
``None``, lists/tuples, or mappings with string keys, nested to a bounded depth.
Values are compared strictly by type as well as content, so ``1`` and ``True``
or ``1`` and ``1.0`` count as different.  Invalid input raises
:class:`ManifestDiffError` (a ``ValueError``) with a message naming the
offending location.  The module is pure: it only uses the standard library and
has no side effects.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Union

__all__ = [
    "MAX_DEPTH",
    "FieldChange",
    "ManifestDiff",
    "ManifestDiffError",
    "ManifestValue",
    "diff_manifests",
]

MAX_DEPTH = 32

ManifestValue = Union[
    str, int, float, bool, None, list, tuple, Mapping
]
ChangeKind = Literal["added", "removed", "changed"]


class ManifestDiffError(ValueError):
    """Raised when a manifest or one of its values is malformed."""


@dataclass(frozen=True)
class FieldChange:
    """One field-level difference between two manifests.

    ``old`` is ``None`` for ``added`` fields and ``new`` is ``None`` for
    ``removed`` fields.  Note that a field whose value is genuinely ``None``
    is reported with ``None`` on that side as well; use ``kind`` to tell
    them apart.
    """

    kind: ChangeKind
    field: str
    old: Any = None
    new: Any = None


@dataclass(frozen=True)
class ManifestDiff:
    """Result of comparing two manifests, each bucket sorted by field name."""

    added: tuple[FieldChange, ...] = ()
    removed: tuple[FieldChange, ...] = ()
    changed: tuple[FieldChange, ...] = ()

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.removed or self.changed)

    def entries(self) -> tuple[FieldChange, ...]:
        """All changes in a single deterministic order: by field, then kind."""
        order = {"added": 0, "removed": 1, "changed": 2}
        return tuple(
            sorted(
                self.added + self.removed + self.changed,
                key=lambda c: (c.field, order[c.kind]),
            )
        )

    def as_dict(self) -> dict[str, list[dict[str, Any]]]:
        """Plain-data representation suitable for JSON serialisation."""
        return {
            bucket: [
                {"field": c.field, "old": c.old, "new": c.new}
                for c in getattr(self, bucket)
            ]
            for bucket in ("added", "removed", "changed")
        }


def _check_value(value: object, path: str, depth: int) -> None:
    if depth > MAX_DEPTH:
        raise ManifestDiffError(f"{path}: nesting deeper than {MAX_DEPTH} levels")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ManifestDiffError(f"{path}: non-finite float {value!r} is not allowed")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_value(item, f"{path}[{index}]", depth + 1)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ManifestDiffError(
                    f"{path}: nested mapping keys must be str, got {type(key).__name__}"
                )
            _check_value(item, f"{path}.{key}", depth + 1)
        return
    raise ManifestDiffError(
        f"{path}: unsupported value type {type(value).__name__}"
    )


def _validate_manifest(manifest: object, name: str) -> dict[str, Any]:
    if not isinstance(manifest, Mapping):
        raise ManifestDiffError(
            f"{name} must be a mapping, got {type(manifest).__name__}"
        )
    result: dict[str, Any] = {}
    for key, value in manifest.items():
        if not isinstance(key, str):
            raise ManifestDiffError(
                f"{name}: field names must be str, got {type(key).__name__} {key!r}"
            )
        if not key.strip():
            raise ManifestDiffError(f"{name}: field names must be non-empty")
        _check_value(value, f"{name}[{key!r}]", 1)
        result[key] = value
    return result


def _same(a: Any, b: Any) -> bool:
    """Equality that also requires matching types at every level."""
    if type(a) is not type(b):
        return False
    if isinstance(a, Mapping):
        if a.keys() != b.keys():
            return False
        return all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def diff_manifests(old: Mapping[str, Any], new: Mapping[str, Any]) -> ManifestDiff:
    """Compare two manifests and return their field-level differences.

    Both arguments are validated first; see the module docstring for the
    accepted value types.  Empty manifests are valid, and comparing a manifest
    with itself yields an empty diff.
    """
    old_fields = _validate_manifest(old, "old")
    new_fields = _validate_manifest(new, "new")

    added: list[FieldChange] = []
    removed: list[FieldChange] = []
    changed: list[FieldChange] = []
    for name in sorted(set(old_fields) | set(new_fields)):
        in_old = name in old_fields
        in_new = name in new_fields
        if in_old and in_new:
            if not _same(old_fields[name], new_fields[name]):
                changed.append(
                    FieldChange("changed", name, old_fields[name], new_fields[name])
                )
        elif in_new:
            added.append(FieldChange("added", name, None, new_fields[name]))
        else:
            removed.append(FieldChange("removed", name, old_fields[name], None))

    return ManifestDiff(
        added=tuple(added), removed=tuple(removed), changed=tuple(changed)
    )
