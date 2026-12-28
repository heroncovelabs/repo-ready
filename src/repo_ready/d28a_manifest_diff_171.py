"""Field-level diffs of release manifests (variant d28a-171).

A release manifest is a JSON-like mapping: string keys mapping to ``None``,
booleans, integers, finite floats, strings, lists of such values, or nested
manifests.  :func:`diff_manifests` compares two manifests and returns one
:class:`FieldChange` per field that was added, removed or changed.

Nested mappings are walked recursively and their fields are addressed by
dotted paths (``build.target``).  Lists are compared as whole values.  Values
are compared strictly, so ``1``, ``1.0`` and ``True`` are all distinct.  The
result is sorted by path segments, so output is deterministic regardless of
dict insertion order.

Inputs are validated up front: anything that is not a well-formed manifest
raises :class:`ManifestDiffError` naming the offending path, and the inputs
are never mutated.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

ChangeKind = Literal["added", "removed", "changed"]

_SCALAR_TYPES = (type(None), bool, int, float, str)


class ManifestDiffError(ValueError):
    """Raised when a manifest is malformed."""


@dataclass(frozen=True)
class FieldChange:
    """A single manifest field that differs between two manifests.

    ``before`` is ``None`` for added fields and ``after`` is ``None`` for
    removed ones; use ``kind`` to tell those apart from a field whose value
    is ``None``.
    """

    path: str
    kind: ChangeKind
    before: object = None
    after: object = None


def diff_manifests(
    before: Mapping[str, object], after: Mapping[str, object]
) -> list[FieldChange]:
    """Return the field changes turning ``before`` into ``after``.

    A field whose value is a mapping on both sides is diffed recursively;
    otherwise any strict difference is reported as a single ``changed``
    entry carrying both values.

    Raises:
        ManifestDiffError: if either manifest is not a mapping, has a key
            that is not a non-empty string without ``.``, or holds a value
            of an unsupported type or a non-finite float.
    """
    _validate(before, "before")
    _validate(after, "after")
    changes: list[FieldChange] = []
    _diff(before, after, (), changes)
    changes.sort(key=lambda change: change.path.split("."))
    return changes


def _diff(
    before: Mapping[str, object],
    after: Mapping[str, object],
    prefix: tuple[str, ...],
    changes: list[FieldChange],
) -> None:
    for key in before.keys() | after.keys():
        path = ".".join((*prefix, key))
        if key not in after:
            changes.append(FieldChange(path, "removed", before=before[key]))
        elif key not in before:
            changes.append(FieldChange(path, "added", after=after[key]))
        else:
            old, new = before[key], after[key]
            if isinstance(old, Mapping) and isinstance(new, Mapping):
                _diff(old, new, (*prefix, key), changes)
            elif not _strict_equal(old, new):
                changes.append(FieldChange(path, "changed", before=old, after=new))


def _strict_equal(left: object, right: object) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _strict_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            _strict_equal(left[key], right[key]) for key in left
        )
    return left == right


def _validate(manifest: object, name: str) -> None:
    if not isinstance(manifest, Mapping):
        raise ManifestDiffError(
            f"{name} manifest must be a mapping, got {type(manifest).__name__}"
        )
    _validate_mapping(manifest, name)


def _validate_mapping(mapping: Mapping[object, object], location: str) -> None:
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise ManifestDiffError(
                f"{location}: keys must be strings, got {type(key).__name__} {key!r}"
            )
        if not key:
            raise ManifestDiffError(f"{location}: keys must be non-empty")
        if "." in key:
            raise ManifestDiffError(f"{location}: key {key!r} must not contain '.'")
        _validate_value(value, f"{location}.{key}")


def _validate_value(value: object, location: str) -> None:
    if isinstance(value, Mapping):
        _validate_mapping(value, location)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate_value(item, f"{location}[{index}]")
    elif not isinstance(value, _SCALAR_TYPES):
        raise ManifestDiffError(
            f"{location}: unsupported value type {type(value).__name__}"
        )
    elif isinstance(value, float) and not math.isfinite(value):
        raise ManifestDiffError(f"{location}: float values must be finite, got {value!r}")
