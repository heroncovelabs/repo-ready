"""Field-level diffs of release manifest dicts (variant d28a-161).

A release manifest is a JSON-like mapping: string keys mapping to ``None``,
booleans, integers, finite floats, strings, lists/tuples of such values, or
nested mappings.  Nested non-empty mappings are flattened into dotted field
paths (``{"build": {"os": "linux"}}`` becomes ``build.os``); lists and empty
mappings are compared as whole values.

:func:`diff_manifests` returns one :class:`FieldChange` per field that was
added, removed or changed, ordered by path segments so the output never
depends on dict insertion order.  Values are compared strictly by type, so
``1``, ``1.0`` and ``True`` are all different values.

Input is validated up front and malformed manifests raise :class:`TypeError`
(wrong types) or :class:`ValueError` (bad keys or non-finite numbers) naming
the offending path.  Inputs are never mutated.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

ChangeKind = Literal["added", "removed", "changed"]

PATH_SEPARATOR = "."

_Path = tuple[str, ...]
_SCALAR_TYPES = (type(None), bool, int, float, str)


@dataclass(frozen=True)
class FieldChange:
    """A single manifest field that differs between two manifests.

    ``before`` is ``None`` for added fields and ``after`` is ``None`` for
    removed ones; use ``kind`` to tell those apart from fields whose value is
    ``None``.
    """

    path: str
    kind: ChangeKind
    before: object
    after: object


def diff_manifests(
    before: Mapping[str, object], after: Mapping[str, object]
) -> list[FieldChange]:
    """Diff two release manifests field by field.

    Raises :class:`TypeError` if either manifest (or any nested value) has an
    unsupported type, and :class:`ValueError` for empty keys, keys containing
    ``"."`` or non-finite floats.
    """
    old = _flatten(before, "before")
    new = _flatten(after, "after")
    changes: list[FieldChange] = []
    for path in sorted(old.keys() | new.keys()):
        name = PATH_SEPARATOR.join(path)
        if path not in new:
            changes.append(FieldChange(name, "removed", old[path], None))
        elif path not in old:
            changes.append(FieldChange(name, "added", None, new[path]))
        elif not _same(old[path], new[path]):
            changes.append(FieldChange(name, "changed", old[path], new[path]))
    return changes


def _flatten(manifest: object, label: str) -> dict[_Path, object]:
    if not isinstance(manifest, Mapping):
        raise TypeError(
            f"{label} manifest must be a mapping, got {type(manifest).__name__}"
        )
    fields: dict[_Path, object] = {}
    _collect(manifest, (), label, fields)
    return fields


def _collect(
    mapping: Mapping[object, object], prefix: _Path, label: str, fields: dict[_Path, object]
) -> None:
    for key, value in mapping.items():
        path = prefix + (_check_key(key, prefix, label),)
        if isinstance(value, Mapping) and value:
            _collect(value, path, label, fields)
        else:
            _validate_value(value, path, label)
            fields[path] = value


def _check_key(key: object, prefix: _Path, label: str) -> str:
    where = _describe(prefix, label)
    if not isinstance(key, str):
        raise TypeError(f"{where}: keys must be strings, got {type(key).__name__} {key!r}")
    if not key:
        raise ValueError(f"{where}: keys must be non-empty")
    if PATH_SEPARATOR in key:
        raise ValueError(f"{where}: key {key!r} must not contain {PATH_SEPARATOR!r}")
    return key


def _validate_value(value: object, path: _Path, label: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{_describe(path, label)}: floats must be finite, got {value!r}")
    if isinstance(value, _SCALAR_TYPES):
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_value(item, path[:-1] + (f"{path[-1]}[{index}]",), label)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _validate_value(item, path + (_check_key(key, path, label),), label)
        return
    raise TypeError(f"{_describe(path, label)}: unsupported value type {type(value).__name__}")


def _describe(path: _Path, label: str) -> str:
    return f"{label} manifest at {PATH_SEPARATOR.join(path)!r}" if path else f"{label} manifest"


def _same(left: object, right: object) -> bool:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(map(_same, left, right))
    return type(left) is type(right) and left == right
