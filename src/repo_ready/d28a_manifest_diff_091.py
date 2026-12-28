"""Field-level diffs of release manifest dictionaries (variant d28a-091).

A release manifest is a mapping of string keys to JSON-like values: ``None``,
``bool``, ``int``, finite ``float``, ``str``, lists/tuples of such values, or
nested mappings.  Nested mappings are flattened into dotted field paths, so
``{"build": {"sha": "abc"}}`` describes the field ``build.sha``.

:func:`diff_manifests` returns one :class:`FieldChange` per field that was
added, removed or changed, sorted by path segments.  Values are compared
strictly by type as well as value, so ``1``, ``1.0`` and ``True`` all differ.
Lists are compared as whole values.  When a field turns from a mapping into a
scalar (or back), it is reported once as ``changed`` at that path.

Malformed manifests raise ``TypeError`` (wrong types) or ``ValueError`` (bad
keys or non-finite numbers) naming the offending path.  Inputs are never
mutated.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

ChangeKind = Literal["added", "removed", "changed"]

_SCALAR_TYPES = (type(None), bool, int, float, str)


@dataclass(frozen=True)
class FieldChange:
    """A single manifest field that differs between two manifests.

    ``before`` is ``None`` for added fields and ``after`` is ``None`` for
    removed ones; use ``kind`` rather than the values to tell them apart,
    since ``None`` is also a valid field value.
    """

    path: str
    kind: ChangeKind
    before: object
    after: object


def diff_manifests(before: Mapping[str, object], after: Mapping[str, object]) -> list[FieldChange]:
    """Diff two release manifests into added, removed and changed fields.

    Both manifests are validated in full before comparison.  The result is
    sorted by the path's dotted segments and is independent of key insertion
    order.
    """
    _validate_manifest(before, "before")
    _validate_manifest(after, "after")
    changes: list[FieldChange] = []
    _diff_mappings(before, after, (), changes)
    changes.sort(key=lambda change: change.path.split("."))
    return changes


def _diff_mappings(
    before: Mapping[str, object],
    after: Mapping[str, object],
    prefix: tuple[str, ...],
    changes: list[FieldChange],
) -> None:
    for key in before.keys() | after.keys():
        segments = prefix + (key,)
        path = ".".join(segments)
        if key not in after:
            changes.append(FieldChange(path, "removed", before[key], None))
        elif key not in before:
            changes.append(FieldChange(path, "added", None, after[key]))
        else:
            old, new = before[key], after[key]
            if isinstance(old, Mapping) and isinstance(new, Mapping):
                _diff_mappings(old, new, segments, changes)
            elif not _strict_equal(old, new):
                changes.append(FieldChange(path, "changed", old, new))


def _strict_equal(left: object, right: object) -> bool:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_strict_equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_strict_equal(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right


def _validate_manifest(manifest: object, label: str) -> None:
    if not isinstance(manifest, Mapping):
        raise TypeError(f"{label} manifest must be a mapping, got {type(manifest).__name__}")
    _validate_mapping(manifest, label)


def _validate_mapping(mapping: Mapping[object, object], path: str) -> None:
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise TypeError(f"{path}: field names must be strings, got {type(key).__name__} {key!r}")
        if not key.strip():
            raise ValueError(f"{path}: field names must be non-empty")
        if "." in key:
            raise ValueError(f"{path}: field name {key!r} must not contain '.'")
        _validate_value(value, f"{path}.{key}")


def _validate_value(value: object, path: str) -> None:
    if isinstance(value, Mapping):
        _validate_mapping(value, path)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_value(item, f"{path}[{index}]")
    elif not isinstance(value, _SCALAR_TYPES):
        raise TypeError(f"{path}: unsupported value type {type(value).__name__}")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path}: float values must be finite, got {value!r}")
