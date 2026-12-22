"""Deterministic diff of dotted keys between two parsed TOML mappings.

Nested tables are flattened to dotted keys (``a.b.c``).  Arrays and empty
tables are leaf values.  Key parts that are not bare TOML keys (for example
parts containing ``.``) are quoted so that flattened keys are unambiguous.
Values are compared type-strictly, so ``1``, ``1.0`` and ``True`` all differ.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True)
class KeyChange:
    """A key present in both mappings whose value differs."""

    key: str
    before: Any
    after: Any


@dataclass(frozen=True)
class TomlKeyDiff:
    """Sorted result of :func:`diff_toml_keys`."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[KeyChange, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.changed)


def _quote_part(part: str) -> str:
    if _BARE_KEY_RE.match(part):
        return part
    escaped = part.replace("\\", "\\\\").replace('"', '\\"')
    escaped = escaped.replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")
    return f'"{escaped}"'


def flatten_toml(data: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten a parsed TOML mapping to ``{dotted_key: value}``.

    Raises ``TypeError`` if ``data`` or any nested table is not a mapping with
    string keys.
    """
    if not isinstance(data, Mapping):
        raise TypeError(f"expected a mapping, got {type(data).__name__}")
    out: dict[str, Any] = {}
    _flatten(data, "", out)
    return out


def _flatten(table: Mapping[Any, Any], prefix: str, out: dict[str, Any]) -> None:
    for key, value in table.items():
        if not isinstance(key, str):
            raise TypeError(f"table keys must be strings, got {type(key).__name__}")
        dotted = prefix + _quote_part(key)
        if isinstance(value, Mapping) and value:
            _flatten(value, dotted + ".", out)
        else:
            out[dotted] = value


def _same(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, Mapping):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return bool(a == b)


def diff_toml_keys(before: Mapping[str, Any], after: Mapping[str, Any]) -> TomlKeyDiff:
    """Compute added, removed and changed dotted keys, each sorted by key."""
    old = flatten_toml(before)
    new = flatten_toml(after)
    added = tuple(sorted(new.keys() - old.keys()))
    removed = tuple(sorted(old.keys() - new.keys()))
    changed = tuple(
        KeyChange(k, old[k], new[k])
        for k in sorted(old.keys() & new.keys())
        if not _same(old[k], new[k])
    )
    return TomlKeyDiff(added=added, removed=removed, changed=changed)
