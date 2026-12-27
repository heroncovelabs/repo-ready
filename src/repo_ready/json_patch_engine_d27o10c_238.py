"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 JSON Pointers.

``apply_patch(doc, patch)`` returns a new document with the patch applied and
never mutates ``doc`` or ``patch``.  All operations run on a deep copy of the
input, so any failure raises :class:`JsonPatchError` and leaves the caller's
document untouched (atomic rollback).

Supported operations: ``add``, ``remove``, ``replace``, ``move``, ``copy`` and
``test``.  Pointers are validated strictly: ``~`` may only appear as ``~0`` or
``~1``, array indices must be canonical non-negative integers (no leading
zeros, no signs), ``-`` is only valid as an ``add`` target past the end of an
array, and a ``move`` may not place a location inside its own source.

Only the standard library is used.
"""

from __future__ import annotations

import copy
import re
from typing import Any, List, Sequence

__all__ = [
    "JsonPatchError",
    "OPERATIONS",
    "apply_patch",
    "escape_token",
    "parse_pointer",
    "unescape_token",
]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")


class JsonPatchError(ValueError):
    """Raised for any invalid pointer, invalid patch, or failed operation."""


# ---------------------------------------------------------------------------
# RFC 6901 pointers
# ---------------------------------------------------------------------------


def escape_token(token: str) -> str:
    """Escape a reference token: ``~`` becomes ``~0`` and ``/`` becomes ``~1``."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token, decoding ``~1`` before ``~0`` (RFC 6901 §4).

    Raises :class:`JsonPatchError` for any ``~`` not followed by ``0`` or ``1``.
    """
    if "~" not in token:
        return token
    out: List[str] = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            nxt = token[i + 1 : i + 2]
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise JsonPatchError(f"invalid escape '~{nxt}' in token {token!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: Any) -> List[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    ``""`` denotes the whole document and yields ``[]``.  Any other pointer must
    start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


# ---------------------------------------------------------------------------
# Helpers operating on the working copy
# ---------------------------------------------------------------------------


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    """Validate an array index token against an array of ``length`` items."""
    if not _INDEX_RE.match(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    idx = int(token)
    limit = length if allow_end else length - 1
    if idx > limit:
        raise JsonPatchError(f"array index {idx} out of range for length {length}")
    return idx


def _resolve(doc: Any, tokens: Sequence[str]) -> Any:
    """Return the value at ``tokens``; raise if any step is missing."""
    cur = doc
    for tok in tokens:
        if isinstance(cur, dict):
            if tok not in cur:
                raise JsonPatchError(f"path component {tok!r} does not exist")
            cur = cur[tok]
        elif isinstance(cur, list):
            if tok == "-":
                raise JsonPatchError("'-' is not a valid array index for reading")
            cur = cur[_array_index(tok, len(cur), allow_end=False)]
        else:
            raise JsonPatchError(f"cannot descend into scalar at {tok!r}")
    return cur


def _container_and_key(doc: Any, tokens: Sequence[str]) -> Any:
    """Return the parent container for ``tokens``, which must be non-empty."""
    if not tokens:
        raise JsonPatchError("root has no parent")
    parent = _resolve(doc, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError("parent of target is not a container")
    return parent


def _add(doc: Any, tokens: Sequence[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _container_and_key(doc, tokens)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    else:
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(key, len(parent), allow_end=True), value)
    return doc


def _remove(doc: Any, tokens: Sequence[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _container_and_key(doc, tokens)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"cannot remove missing key {key!r}")
        del parent[key]
    else:
        if key == "-":
            raise JsonPatchError("'-' is not a valid array index for remove")
        del parent[_array_index(key, len(parent), allow_end=False)]
    return doc


def _replace(doc: Any, tokens: Sequence[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _container_and_key(doc, tokens)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"cannot replace missing key {key!r}")
        parent[key] = value
    else:
        if key == "-":
            raise JsonPatchError("'-' is not a valid array index for replace")
        parent[_array_index(key, len(parent), allow_end=False)] = value
    return doc


def _json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality where booleans are distinct from numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if type(a) is not type(b) and not (
        isinstance(a, (int, float)) and isinstance(b, (int, float))
    ):
        return False
    return a == b


# ---------------------------------------------------------------------------
# Patch application
# ---------------------------------------------------------------------------


def _validate_operation(index: int, op: Any) -> None:
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    name = op.get("op")
    if name not in OPERATIONS:
        raise JsonPatchError(f"operation {index} has unsupported op {name!r}")
    if "path" not in op:
        raise JsonPatchError(f"operation {index} ({name}) is missing 'path'")
    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError(f"operation {index} ({name}) is missing 'value'")
    if name in ("move", "copy") and "from" not in op:
        raise JsonPatchError(f"operation {index} ({name}) is missing 'from'")


def _apply_one(doc: Any, op: dict) -> Any:
    name = op["op"]
    path = parse_pointer(op["path"])
    if name == "add":
        return _add(doc, path, copy.deepcopy(op["value"]))
    if name == "replace":
        return _replace(doc, path, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(doc, path)
    if name == "test":
        actual = _resolve(doc, path)
        if not _json_equal(actual, op["value"]):
            raise JsonPatchError(f"test failed at {op['path']!r}")
        return doc

    source = parse_pointer(op["from"])
    if name == "copy":
        value = copy.deepcopy(_resolve(doc, source))
        return _add(doc, path, value)

    # move
    if len(path) > len(source) and path[: len(source)] == source:
        raise JsonPatchError("cannot move a location into one of its own children")
    value = _resolve(doc, source)
    doc = _remove(doc, source)
    return _add(doc, path, value)


def apply_patch(doc: Any, patch: Any) -> Any:
    """Apply an RFC 6902 ``patch`` (a list of operations) to ``doc``.

    Returns the patched document.  The inputs are not modified.  If any
    operation fails, :class:`JsonPatchError` is raised and no partial result
    escapes.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    for index, op in enumerate(patch):
        _validate_operation(index, op)

    working = copy.deepcopy(doc)
    for index, op in enumerate(patch):
        try:
            working = _apply_one(working, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({op['op']}) failed: {exc}") from None
    return working
