"""Field-level diffs of release manifest dicts (variant d28a-011).

A release manifest is a JSON-like mapping: string keys mapping to strings,
integers, finite floats, booleans, ``None``, lists of such values, or nested
mappings.  :func:`diff_manifests` flattens nested mappings into dotted field
paths (``build.target``) and returns one :class:`FieldChange` per path that
was added, removed or changed, sorted by path.

Lists and empty mappings are compared as whole values.  Comparison is
type-aware, so ``1``, ``1.0`` and ``True`` are all different values.  Inputs
are validated up front and never mutated; anything outside the supported
shape raises :class:`ManifestDiffError` naming the offending side and path.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

ChangeKind = Literal["added", "removed", "changed"]

_PATH_SEPARATOR = "."
_SCALAR_TYPES = (str, int, float, bool, type(None))


class ManifestDiffError(ValueError):
    """Raised when a manifest does not have the supported shape."""


@dataclass(frozen=True)
class FieldChange:
    """A single manifest field that differs between two manifests.

    ``before`` is ``None`` for added fields and ``after`` is ``None`` for
    removed ones.  Because field values may themselves be ``None``, use
    ``kind`` rather than ``before``/``after`` to tell the cases apart.
    """

    path: str
    kind: ChangeKind
    before: object = None
    after: object = None


def diff_manifests(
    before: Mapping[str, object], after: Mapping[str, object]
) -> list[FieldChange]:
    """Return the field changes turning ``before`` into ``after``, sorted by path."""
    old = _flatten(before, "before")
    new = _flatten(after, "after")
    changes: list[FieldChange] = []
    for path in sorted(old.keys() | new.keys()):
        if path not in old:
            changes.append(FieldChange(path, "added", after=new[path]))
        elif path not in new:
            changes.append(FieldChange(path, "removed", before=old[path]))
        elif _canonical(old[path]) != _canonical(new[path]):
            changes.append(FieldChange(path, "changed", old[path], new[path]))
    return changes


def _flatten(manifest: object, side: str) -> dict[str, object]:
    if not isinstance(manifest, Mapping):
        raise ManifestDiffError(
            f"{side} manifest must be a mapping, got {type(manifest).__name__}"
        )
    fields: dict[str, object] = {}
    _collect(manifest, "", side, fields)
    return fields


def _collect(
    mapping: Mapping[object, object], prefix: str, side: str, fields: dict[str, object]
) -> None:
    for key, value in mapping.items():
        path = _join(prefix, key, side)
        if isinstance(value, Mapping) and value:
            _collect(value, path, side, fields)
        else:
            _validate_value(value, path, side)
            fields[path] = value


def _join(prefix: str, key: object, side: str) -> str:
    location = f" under {prefix!r}" if prefix else ""
    if not isinstance(key, str):
        raise ManifestDiffError(
            f"{side} manifest key{location} must be a string, got {type(key).__name__}"
        )
    if not key:
        raise ManifestDiffError(f"{side} manifest key{location} must not be empty")
    if _PATH_SEPARATOR in key:
        raise ManifestDiffError(
            f"{side} manifest key {key!r}{location} must not contain {_PATH_SEPARATOR!r}"
        )
    return f"{prefix}{_PATH_SEPARATOR}{key}" if prefix else key


def _validate_value(value: object, path: str, side: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ManifestDiffError(
            f"{side} manifest field {path!r} must be a finite number, got {value!r}"
        )
    if isinstance(value, _SCALAR_TYPES):
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_value(item, f"{path}[{index}]", side)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _validate_value(item, _join(path, key, side), side)
        return
    raise ManifestDiffError(
        f"{side} manifest field {path!r} has unsupported type {type(value).__name__}"
    )


def _canonical(value: object) -> str:
    # Validation guarantees only mappings fall through to ``default``.
    return json.dumps(value, sort_keys=True, allow_nan=False, default=dict)
