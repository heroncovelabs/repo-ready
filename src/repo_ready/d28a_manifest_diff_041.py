"""Deterministic field-level diff of two release manifest mappings (d28a-041).

``diff_manifests`` compares two manifest dicts and reports every field that was
added, removed or changed.  Nested mappings are flattened into dotted field
paths (``{"build": {"python": "3.12"}}`` is the field ``build.python``), and
lists or tuples are compared as whole values.

The result is a frozen :class:`ManifestDiff` whose :attr:`ManifestDiff.changes`
is sorted by field path, so identical inputs always produce identical output.
Inputs are validated strictly: anything that is not a JSON-like value raises
``TypeError``, and malformed keys or values (empty or dotted keys, non-finite
floats, excessive nesting) raise ``ValueError``.  Inputs are never mutated and
the module has no side effects; only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = [
    "MAX_DEPTH",
    "ChangeKind",
    "FieldChange",
    "ManifestDiff",
    "diff_manifests",
]

ChangeKind = Literal["added", "removed", "changed"]

#: Maximum nesting depth of mappings (and lists) accepted in a manifest.
MAX_DEPTH = 32

_KIND_ORDER: dict[str, int] = {"added": 0, "removed": 1, "changed": 2}


@dataclass(frozen=True)
class FieldChange:
    """A single manifest field that differs between the two inputs.

    ``before`` is ``None`` for added fields and ``after`` is ``None`` for
    removed fields.  Lists are reported as tuples so the record is immutable.
    """

    path: str
    kind: ChangeKind
    before: Any
    after: Any


@dataclass(frozen=True)
class ManifestDiff:
    """The ordered set of field changes between two manifests."""

    changes: tuple[FieldChange, ...] = field(default_factory=tuple)

    @property
    def is_empty(self) -> bool:
        """True when the two manifests have identical fields and values."""
        return not self.changes

    @property
    def added(self) -> tuple[FieldChange, ...]:
        return tuple(c for c in self.changes if c.kind == "added")

    @property
    def removed(self) -> tuple[FieldChange, ...]:
        return tuple(c for c in self.changes if c.kind == "removed")

    @property
    def changed(self) -> tuple[FieldChange, ...]:
        return tuple(c for c in self.changes if c.kind == "changed")


def diff_manifests(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> ManifestDiff:
    """Compare two manifest mappings and report added, removed and changed fields.

    Returns a :class:`ManifestDiff` whose changes are sorted by dotted field
    path.  Two empty mappings produce an empty diff.  Values of different types
    are always reported as changed (``1`` and ``True`` differ, as do ``1`` and
    ``1.0``).

    Raises ``TypeError`` if either argument is not a mapping or contains a value
    that is not a supported JSON-like type, and ``ValueError`` for empty or
    dotted keys, non-finite floats, or nesting deeper than :data:`MAX_DEPTH`.
    """
    before_fields = _flatten(before, "before")
    after_fields = _flatten(after, "after")

    changes: list[FieldChange] = []
    for path in before_fields.keys() | after_fields.keys():
        in_before = path in before_fields
        in_after = path in after_fields
        if in_before and not in_after:
            changes.append(FieldChange(path, "removed", before_fields[path], None))
        elif in_after and not in_before:
            changes.append(FieldChange(path, "added", None, after_fields[path]))
        elif not _same(before_fields[path], after_fields[path]):
            changes.append(
                FieldChange(path, "changed", before_fields[path], after_fields[path])
            )

    changes.sort(key=lambda c: (c.path, _KIND_ORDER[c.kind]))
    return ManifestDiff(changes=tuple(changes))


def _flatten(manifest: object, label: str) -> dict[str, Any]:
    if not isinstance(manifest, Mapping):
        raise TypeError(
            f"{label} manifest must be a mapping, got {type(manifest).__name__}"
        )
    fields: dict[str, Any] = {}
    _collect(manifest, "", fields, depth=0, label=label)
    return fields


def _collect(
    mapping: Mapping[Any, Any],
    prefix: str,
    fields: dict[str, Any],
    depth: int,
    label: str,
) -> None:
    if depth > MAX_DEPTH:
        raise ValueError(
            f"{label} manifest is nested deeper than {MAX_DEPTH} levels"
            + (f" at {prefix!r}" if prefix else "")
        )
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise TypeError(
                f"{label} manifest keys must be strings, got "
                f"{type(key).__name__} under {prefix or '<root>'!r}"
            )
        if not key:
            raise ValueError(
                f"{label} manifest has an empty key under {prefix or '<root>'!r}"
            )
        if "." in key:
            raise ValueError(
                f"{label} manifest key {key!r} contains '.', which is reserved "
                "as the field path separator"
            )
        path = prefix + key
        if isinstance(value, Mapping) and value:
            _collect(value, path + ".", fields, depth + 1, label)
        elif isinstance(value, Mapping):
            fields[path] = {}
        else:
            fields[path] = _freeze(value, path, label, depth + 1)


def _freeze(value: object, path: str, label: str, depth: int) -> Any:
    """Validate a leaf value and convert lists to tuples."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} manifest field {path!r} is not a finite float")
        return value
    if isinstance(value, (list, tuple)):
        if depth > MAX_DEPTH:
            raise ValueError(
                f"{label} manifest is nested deeper than {MAX_DEPTH} levels at {path!r}"
            )
        return tuple(_freeze(item, path, label, depth + 1) for item in value)
    raise TypeError(
        f"{label} manifest field {path!r} has unsupported type {type(value).__name__}"
    )


def _same(a: Any, b: Any) -> bool:
    """Equality that also requires matching types (so ``1`` != ``True``)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return not a and not b
    return a == b
