"""Deterministic field-level diffs of release manifests (variant d28a-071).

A release manifest is a mapping of string keys to JSON-like values: ``None``,
booleans, integers, finite floats, strings, lists of such values and nested
mappings.  Nested mappings are flattened into dotted field paths
(``{"build": {"sha": "abc"}}`` becomes ``build.sha``); lists and empty
mappings are compared as whole values.

:func:`diff_manifests` returns one :class:`FieldChange` per field that was
added, removed or changed, sorted by path segments so the output never depends
on key insertion order.  Values are compared strictly by type, so ``1``,
``1.0`` and ``True`` are all distinct.  Malformed manifests raise
:class:`TypeError` or :class:`ValueError` naming the offending field.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

ChangeKind = Literal["added", "removed", "changed"]

_SEPARATOR = "."
_SCALAR_TYPES = (type(None), bool, int, float, str)


@dataclass(frozen=True)
class FieldChange:
    """A single manifest field that differs between two manifests.

    ``before`` is ``None`` for added fields and ``after`` is ``None`` for
    removed ones; use ``kind`` rather than ``None`` checks to tell them apart,
    since ``None`` is also a valid field value.
    """

    path: str
    kind: ChangeKind
    before: object
    after: object


def diff_manifests(
    before: Mapping[str, object], after: Mapping[str, object]
) -> list[FieldChange]:
    """Diff two release manifests field by field.

    Both manifests are validated in full before any comparison, so a malformed
    manifest is always reported even when the other one is empty.  Keys must
    be non-empty strings without ``"."``, which is reserved as the path
    separator.
    """
    old = _flatten(before, "before")
    new = _flatten(after, "after")
    changes: list[FieldChange] = []
    for segments in sorted(old.keys() | new.keys()):
        path = _SEPARATOR.join(segments)
        if segments not in new:
            changes.append(FieldChange(path, "removed", old[segments], None))
        elif segments not in old:
            changes.append(FieldChange(path, "added", None, new[segments]))
        elif not _same(old[segments], new[segments]):
            changes.append(FieldChange(path, "changed", old[segments], new[segments]))
    return changes


def _flatten(manifest: object, label: str) -> dict[tuple[str, ...], object]:
    if not isinstance(manifest, Mapping):
        raise TypeError(f"{label} manifest must be a mapping, got {type(manifest).__name__}")
    fields: dict[tuple[str, ...], object] = {}
    _collect(manifest, (), label, fields)
    return fields


def _collect(
    mapping: Mapping[object, object],
    prefix: tuple[str, ...],
    label: str,
    fields: dict[tuple[str, ...], object],
) -> None:
    for key, value in mapping.items():
        where = _SEPARATOR.join(prefix) or "<root>"
        if not isinstance(key, str):
            raise TypeError(
                f"{label} manifest key under {where} must be a string, got {type(key).__name__}"
            )
        if not key or _SEPARATOR in key:
            raise ValueError(
                f"{label} manifest key {key!r} under {where} must be non-empty "
                f"and must not contain {_SEPARATOR!r}"
            )
        segments = (*prefix, key)
        if isinstance(value, Mapping) and value:
            _collect(value, segments, label, fields)
        else:
            _validate_value(value, f"{label} manifest field {_SEPARATOR.join(segments)}")
            fields[segments] = value


def _validate_value(value: object, where: str) -> None:
    """Validate a leaf value; mappings here are list items or empty mappings."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{where} key must be a string, got {type(key).__name__}")
            _validate_value(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate_value(item, f"{where}[{index}]")
    elif not isinstance(value, _SCALAR_TYPES):
        raise TypeError(f"{where} has unsupported type {type(value).__name__}")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{where} must be a finite number, got {value!r}")


def _same(left: object, right: object) -> bool:
    """Compare validated values, treating differing scalar types as different."""
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_same, left, right))
    return type(left) is type(right) and left == right
