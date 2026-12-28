"""Compare two release manifests field by field (variant d28a-001).

A manifest is a mapping from non-empty string field names to JSON-like values
(``None``, ``bool``, ``int``, finite ``float``, ``str``, lists/tuples and
nested mappings with string keys).  :func:`diff_manifests` returns a
:class:`ManifestDiff` listing top-level fields that were added, removed or
changed, each group sorted by field name so the output is deterministic.

The module is pure: it reads its inputs, never mutates them, performs no I/O
and depends only on the standard library.  Invalid inputs raise
:class:`ManifestValidationError` (a ``ValueError`` subclass) with a message
naming the offending path.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = [
    "MAX_DEPTH",
    "FieldChange",
    "ManifestDiff",
    "ManifestValidationError",
    "diff_manifests",
    "validate_manifest",
]

MAX_DEPTH = 32
"""Maximum nesting depth of containers inside a manifest value."""

ChangeKind = Literal["added", "removed", "changed"]


class ManifestValidationError(ValueError):
    """Raised when a manifest or one of its values is malformed."""


@dataclass(frozen=True)
class FieldChange:
    """One top-level manifest field that differs between two releases.

    ``before`` is ``None`` for ``added`` fields and ``after`` is ``None`` for
    ``removed`` fields.  Note that a field whose value is ``None`` on one side
    is therefore distinguished through ``kind``, not through the value.
    """

    name: str
    kind: ChangeKind
    before: Any = None
    after: Any = None


@dataclass(frozen=True)
class ManifestDiff:
    """Result of comparing two manifests; every tuple is sorted by field name."""

    added: tuple[FieldChange, ...] = field(default_factory=tuple)
    removed: tuple[FieldChange, ...] = field(default_factory=tuple)
    changed: tuple[FieldChange, ...] = field(default_factory=tuple)

    @property
    def is_empty(self) -> bool:
        """True when the two manifests carry identical fields."""
        return not (self.added or self.removed or self.changed)

    def entries(self) -> tuple[FieldChange, ...]:
        """All changes ordered by field name, then by kind."""
        combined = self.added + self.removed + self.changed
        return tuple(sorted(combined, key=lambda c: (c.name, c.kind)))


def validate_manifest(manifest: object, *, label: str = "manifest") -> dict[str, Any]:
    """Validate ``manifest`` and return a deep-copied plain ``dict``.

    Raises :class:`ManifestValidationError` if it is not a mapping, if a field
    name is not a non-empty string, or if any value is not JSON-like or nests
    deeper than :data:`MAX_DEPTH`.
    """
    if not isinstance(manifest, Mapping):
        raise ManifestValidationError(
            f"{label} must be a mapping, got {type(manifest).__name__}"
        )
    result: dict[str, Any] = {}
    for key, value in manifest.items():
        _check_key(key, label)
        result[key] = _check_value(value, f"{label}[{key!r}]", 1)
    return result


def diff_manifests(before: object, after: object) -> ManifestDiff:
    """Compare two release manifests and list field-level changes.

    Values are compared strictly by type as well as by value, so ``True`` and
    ``1`` (or ``1`` and ``1.0``) count as different.  Lists are compared
    element-wise (tuples are treated as lists); a change inside a nested mapping is reported against the
    top-level field that contains it.
    """
    old = validate_manifest(before, label="before")
    new = validate_manifest(after, label="after")

    added: list[FieldChange] = []
    removed: list[FieldChange] = []
    changed: list[FieldChange] = []
    for name in sorted(set(old) | set(new)):
        if name not in old:
            added.append(FieldChange(name, "added", None, copy.deepcopy(new[name])))
        elif name not in new:
            removed.append(FieldChange(name, "removed", copy.deepcopy(old[name]), None))
        elif not _same(old[name], new[name]):
            changed.append(
                FieldChange(name, "changed", copy.deepcopy(old[name]), copy.deepcopy(new[name]))
            )
    return ManifestDiff(tuple(added), tuple(removed), tuple(changed))


def _check_key(key: object, label: str) -> None:
    if not isinstance(key, str):
        raise ManifestValidationError(
            f"{label} field names must be str, got {type(key).__name__}: {key!r}"
        )
    if not key.strip():
        raise ManifestValidationError(f"{label} field names must be non-empty")


def _check_value(value: object, path: str, depth: int) -> Any:
    if depth > MAX_DEPTH:
        raise ManifestValidationError(f"{path} exceeds maximum nesting depth {MAX_DEPTH}")
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ManifestValidationError(f"{path} must be a finite number, got {value!r}")
        return value
    if isinstance(value, (list, tuple)):
        return [_check_value(item, f"{path}[{i}]", depth + 1) for i, item in enumerate(value)]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ManifestValidationError(
                    f"{path} keys must be str, got {type(key).__name__}: {key!r}"
                )
            out[key] = _check_value(item, f"{path}[{key!r}]", depth + 1)
        return out
    raise ManifestValidationError(
        f"{path} has unsupported type {type(value).__name__}"
    )


def _same(a: Any, b: Any) -> bool:
    """Strict equality: types must match at every level."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b
