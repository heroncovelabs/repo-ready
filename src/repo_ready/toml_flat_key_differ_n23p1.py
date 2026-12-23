"""Deterministic key-level diffs of parsed TOML configuration mappings.

``diff_toml_flat_keys(before, after)`` flattens two mappings, such as those
returned by :func:`tomllib.load`, into dotted keys and reports which keys were
added, removed or changed.

Flattening rules:

* non-empty tables are descended into, so ``[tool.x]`` with ``y = 1`` yields
  the single key ``tool.x.y``;
* every other value is a leaf, including arrays (and arrays of tables) and
  empty tables;
* key segments that are not TOML bare keys are quoted as TOML basic strings, so
  the literal key ``"a.b"`` never collides with key ``b`` of table ``a``.

Because only leaves are compared, a value replaced by a non-empty table (or the
reverse) is reported as removed and added keys rather than as a change.

Values are compared as TOML values: types must match (``1``, ``1.0``, ``true``
and ``"1"`` all differ), array order matters, table key order does not, ``nan``
equals ``nan``, and date-times must agree on their UTC offset as well as on the
instant.  Only key names are reported, never values, so secrets held in a
configuration do not reach the result.

Only the standard library is used.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

__all__ = ["TomlKeyDiff", "diff_toml_flat_keys", "flatten_toml_keys"]

_BARE_KEY_RE = re.compile(r"[A-Za-z0-9_-]+")
_ESCAPES = {
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
    '"': '\\"',
    "\\": "\\\\",
}


@dataclass(frozen=True)
class TomlKeyDiff:
    """Dotted keys that differ between two configurations, each tuple sorted."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()


def flatten_toml_keys(document: Mapping[str, object]) -> dict[str, object]:
    """Map each leaf of ``document`` from its dotted key to its value.

    The result is ordered by dotted key.  An empty ``document`` yields an empty
    dictionary.  Raises :class:`TypeError` when ``document`` is not a mapping or
    a table holds a key that is not a string.
    """
    if not isinstance(document, Mapping):
        raise TypeError("TOML document must be a mapping")
    leaves: dict[str, object] = {}
    pending: list[tuple[str, Mapping[str, object]]] = [("", document)]
    while pending:
        prefix, table = pending.pop()
        for key, value in table.items():
            if not isinstance(key, str):
                raise TypeError(f"TOML keys must be strings, got {type(key).__name__}")
            path = prefix + _format_segment(key)
            if isinstance(value, Mapping) and value:
                pending.append((path + ".", value))
            else:
                leaves[path] = value
    return dict(sorted(leaves.items()))


def diff_toml_flat_keys(
    before: Mapping[str, object], after: Mapping[str, object]
) -> TomlKeyDiff:
    """Compare two parsed TOML mappings by dotted key.

    Raises :class:`TypeError` under the same conditions as
    :func:`flatten_toml_keys`.
    """
    old = flatten_toml_keys(before)
    new = flatten_toml_keys(after)
    return TomlKeyDiff(
        added=tuple(key for key in new if key not in old),
        removed=tuple(key for key in old if key not in new),
        changed=tuple(
            key for key in old if key in new and not _same_value(old[key], new[key])
        ),
    )


def _format_segment(key: str) -> str:
    if _BARE_KEY_RE.fullmatch(key):
        return key
    return '"' + "".join(_escape(char) for char in key) + '"'


def _escape(char: str) -> str:
    if char in _ESCAPES:
        return _ESCAPES[char]
    if char < " " or char == "\x7f":
        return f"\\u{ord(char):04X}"
    return char


def _same_value(old: object, new: object) -> bool:
    if type(old) is not type(new):
        return False
    if isinstance(old, Mapping):
        return old.keys() == new.keys() and all(
            _same_value(value, new[key]) for key, value in old.items()
        )
    if isinstance(old, (list, tuple)):
        return len(old) == len(new) and all(map(_same_value, old, new))
    if isinstance(old, float) and math.isnan(old):
        return math.isnan(new)
    if isinstance(old, datetime):
        return old == new and old.utcoffset() == new.utcoffset()
    return old == new
