"""Diff two parsed TOML mappings by their flattened dotted keys.

Pure standard library.  :func:`flattenTomlKeys` turns a nested mapping, as
returned by :mod:`tomllib`, into a dict from dotted key to leaf value:
``{"tool": {"lint": {"strict": True}}}`` becomes ``{"tool.lint.strict": True}``.
Nested tables are expanded; every other value (string, number, boolean,
datetime, array, or an empty table) is a leaf.

:func:`diffTomlFlatKeys` compares the flattened keys of ``before`` and
``after`` and returns one :class:`FlatKeyChange` per difference:

``added``
    A dotted key that only ``after`` has.  ``before`` is ``None``.
``removed``
    A dotted key that only ``before`` has.  ``after`` is ``None``.
``changed``
    A dotted key present in both whose values differ.

Values are compared with their types, so ``1``, ``1.0`` and ``True`` are
all different.  Arrays are compared element by element with the same rule.

Keys must be non-empty strings whose dot-separated segments are all
non-empty.  A quoted TOML key may contain a dot, but it must not collide
with a nested path that flattens to the same dotted key.

Changes are sorted by dotted key, so the result depends only on the content
of the two mappings.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "CHANGE_KINDS",
    "FlatKeyChange",
    "diffTomlFlatKeys",
    "flattenTomlKeys",
]

#: Kinds of change, as reported in :attr:`FlatKeyChange.kind`.
CHANGE_KINDS = ("added", "removed", "changed")


@dataclass(frozen=True)
class FlatKeyChange:
    """One difference between the flattened keys of two TOML mappings.

    ``before`` is the value in the first mapping and ``after`` the value in
    the second; ``None`` stands for a key that is absent on that side.
    """

    kind: str
    key: str
    before: object
    after: object

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _check_name(name: object, prefix: str, label: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{label}: key {name!r} under {prefix or 'the top level'} must be a string")
    if not name or any(not segment for segment in name.split(".")):
        raise ValueError(f"{label}: key {name!r} must be non-empty with no empty dotted segment")
    return name


def _flatten_into(table: Mapping, prefix: str, label: str, out: dict[str, object]) -> None:
    for name, value in table.items():
        checked = _check_name(name, prefix, label)
        key = f"{prefix}.{checked}" if prefix else checked
        if isinstance(value, Mapping) and value:
            _flatten_into(value, key, label, out)
            continue
        if key in out:
            raise ValueError(f"{label}: dotted key {key!r} is defined more than once")
        out[key] = dict(value) if isinstance(value, Mapping) else value


def flattenTomlKeys(document: object, label: str = "document") -> dict[str, object]:
    """Return ``document`` as a dict from dotted key to leaf value.

    Args:
        document: A parsed TOML mapping.
        label: Name used in error messages.

    Returns:
        A new dict.  Nested non-empty tables are expanded; an empty table is
        kept as a leaf value.

    Raises:
        TypeError: When ``document`` or a key is not of the required type.
        ValueError: When a key is empty or has an empty dotted segment, or two
            entries flatten to the same dotted key.
    """
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    out: dict[str, object] = {}
    _flatten_into(document, "", label, out)
    return out


def _same(first: object, second: object) -> bool:
    if isinstance(first, list) and isinstance(second, list):
        return len(first) == len(second) and all(
            _same(a, b) for a, b in zip(first, second)
        )
    return type(first) is type(second) and first == second


def diffTomlFlatKeys(before: object, after: object) -> list[FlatKeyChange]:
    """Return the added, removed and changed dotted keys from ``before`` to ``after``.

    Args:
        before: The previous parsed TOML mapping.
        after: The new parsed TOML mapping.

    Returns:
        One :class:`FlatKeyChange` per differing dotted key, sorted by key.
        An empty list means the two mappings have the same flattened content.

    Raises:
        TypeError: When a document or a key is not of the required type.
        ValueError: When a key is malformed or a dotted key is defined twice.
    """
    old_keys = flattenTomlKeys(before, "before")
    new_keys = flattenTomlKeys(after, "after")
    changes: list[FlatKeyChange] = []
    for key in sorted(set(old_keys) | set(new_keys)):
        if key not in new_keys:
            changes.append(FlatKeyChange("removed", key, old_keys[key], None))
        elif key not in old_keys:
            changes.append(FlatKeyChange("added", key, None, new_keys[key]))
        elif not _same(old_keys[key], new_keys[key]):
            changes.append(FlatKeyChange("changed", key, old_keys[key], new_keys[key]))
    return changes
