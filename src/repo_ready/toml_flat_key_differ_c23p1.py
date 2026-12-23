"""Diff two parsed TOML documents by their flattened dotted keys.

Both inputs are mappings as produced by :func:`tomllib.loads`.  Nested tables
are flattened into dotted keys (``tool.pytest.ini_options``); every other value,
including arrays and arrays of tables, is compared as a single leaf.  Empty
tables are kept as leaves so that adding or removing one is still reported.

Key segments that are not TOML bare keys (``A-Za-z0-9_-``) are written as
quoted basic strings, so ``{"a.b": 1}`` flattens to ``"a.b"`` and never
collides with ``{"a": {"b": 1}}``.  Values are compared strictly by TOML type:
``1``, ``1.0`` and ``true`` are all different, and ``nan`` equals ``nan``.

Invalid input raises: :class:`TypeError` for non-mapping documents, non-string
keys or values that are not TOML types, and :class:`ValueError` for
self-referencing tables or arrays.
"""

from __future__ import annotations

import datetime
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass

_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_SCALAR_TYPES = (str, bool, int, float, datetime.datetime, datetime.date, datetime.time)
_ESCAPES = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\t": "\\t", "\n": "\\n", "\f": "\\f", "\r": "\\r"}


@dataclass(frozen=True)
class TomlKeyDiff:
    """Sorted dotted keys that were added, removed or changed."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.changed)


def diff_toml_keys(before: Mapping[str, object], after: Mapping[str, object]) -> TomlKeyDiff:
    """Return the dotted keys added, removed and changed from ``before`` to ``after``."""
    old = flatten_toml(before)
    new = flatten_toml(after)
    return TomlKeyDiff(
        added=tuple(sorted(new.keys() - old.keys())),
        removed=tuple(sorted(old.keys() - new.keys())),
        changed=tuple(sorted(key for key in old.keys() & new.keys() if not _same(old[key], new[key]))),
    )


def flatten_toml(document: Mapping[str, object]) -> dict[str, object]:
    """Flatten nested tables of ``document`` into a ``{dotted_key: value}`` dict."""
    if not isinstance(document, Mapping):
        raise TypeError(f"TOML document must be a mapping, got {type(document).__name__}")
    flat: dict[str, object] = {}
    _flatten(document, "", flat, set())
    return flat


def quote_key(segment: str) -> str:
    """Return ``segment`` as a TOML key: bare if possible, otherwise a basic string."""
    if not isinstance(segment, str):
        raise TypeError(f"TOML keys must be strings, got {type(segment).__name__}")
    if _BARE_KEY_RE.match(segment):
        return segment
    return '"' + "".join(_escape_char(char) for char in segment) + '"'


def _escape_char(char: str) -> str:
    if char in _ESCAPES:
        return _ESCAPES[char]
    if ord(char) < 0x20 or ord(char) == 0x7F:
        return f"\\u{ord(char):04X}"
    return char


def _flatten(table: Mapping[object, object], prefix: str, flat: dict[str, object], active: set[int]) -> None:
    if id(table) in active:
        raise ValueError(f"self-referencing table at {prefix or '<root>'}")
    active.add(id(table))
    for segment, value in table.items():
        key = prefix + quote_key(segment)  # type: ignore[arg-type]
        if isinstance(value, Mapping) and value:
            _flatten(value, key + ".", flat, active)
        else:
            _validate_value(value, key, active)
            flat[key] = value
    active.discard(id(table))


def _validate_value(value: object, key: str, active: set[int]) -> None:
    if isinstance(value, _SCALAR_TYPES):
        return
    if isinstance(value, Mapping):
        if value:
            _flatten(value, key + ".", {}, active)
        return
    if isinstance(value, list):
        if id(value) in active:
            raise ValueError(f"self-referencing array at {key}")
        active.add(id(value))
        for item in value:
            _validate_value(item, key, active)
        active.discard(id(value))
        return
    raise TypeError(f"unsupported TOML value at {key}: {type(value).__name__}")


def _same(left: object, right: object) -> bool:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    if type(left) is not type(right):
        return False
    if isinstance(left, float) and isinstance(right, float):
        return left == right or (math.isnan(left) and math.isnan(right))
    return left == right
