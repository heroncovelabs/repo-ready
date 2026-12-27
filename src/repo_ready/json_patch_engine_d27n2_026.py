"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

The public entry point is :func:`apply_patch`. It never mutates the caller's
document: all operations run against a deep copy, so any failure leaves the
input untouched (atomic rollback) and success returns a fresh document.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "PatchTestFailedError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
    "validate_pointer",
]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(Exception):
    """Raised when a patch document or operation is invalid."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


class PatchTestFailedError(JsonPatchError):
    """Raised when a ``test`` operation does not match."""


# --------------------------------------------------------------------------
# JSON Pointer (RFC 6901)
# --------------------------------------------------------------------------


def _unescape(token: str) -> str:
    out = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in "01":
                raise JsonPointerError(f"invalid '~' escape in token {token!r}")
            out.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    The empty string denotes the whole document and yields ``[]``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must start with '/': {pointer!r}")
    return [_unescape(tok) for tok in pointer[1:].split("/")]


def validate_pointer(pointer: str) -> None:
    """Raise :class:`JsonPointerError` if *pointer* is not well formed."""
    parse_pointer(pointer)


def _index(token: str, length: int, allow_end: bool) -> int:
    """Validate an array index token against a list of *length* items."""
    if allow_end and token == "-":
        return length
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    idx = int(token)
    limit = length if allow_end else length - 1
    if idx > limit:
        raise JsonPointerError(f"array index {idx} out of range")
    return idx


def _step(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"key {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, len(container), allow_end=False)]
    raise JsonPointerError(f"cannot traverse into scalar at {token!r}")


def _get(doc: Any, tokens: list[str]) -> Any:
    node = doc
    for tok in tokens:
        node = _step(node, tok)
    return node


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value that *pointer* addresses inside *doc*.

    The result is a reference into *doc*; the input is not modified.
    """
    return _get(doc, parse_pointer(pointer))


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality where booleans never equal numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if type(a) is not type(b):
        return False
    return a == b


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _get(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_index(last, len(parent), allow_end=True), value)
    else:
        raise JsonPointerError("cannot add into a scalar value")
    return doc


def _remove(doc: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _get(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"key {last!r} not found")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_index(last, len(parent), allow_end=False)]
    else:
        raise JsonPointerError("cannot remove from a scalar value")
    return doc


def _replace(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    # Existence check: replace requires the target to already exist.
    _get(doc, tokens)
    return _add(_remove(doc, tokens), tokens, value)


def _require(op: dict, index: int, key: str) -> Any:
    if key not in op:
        raise JsonPatchError(f"operation {index}: missing '{key}'")
    return op[key]


def _is_proper_prefix(prefix: list[str], tokens: list[str]) -> bool:
    return len(prefix) < len(tokens) and tokens[: len(prefix)] == prefix


# --------------------------------------------------------------------------
# Patch application
# --------------------------------------------------------------------------


def _apply_one(doc: Any, op: dict, index: int) -> Any:
    name = op.get("op")
    if name not in _OPS:
        raise JsonPatchError(f"operation {index}: unknown op {name!r}")
    path = _require(op, index, "path")
    if not isinstance(path, str):
        raise JsonPatchError(f"operation {index}: 'path' must be a string")
    tokens = parse_pointer(path)

    if name == "add":
        return _add(doc, tokens, copy.deepcopy(_require(op, index, "value")))
    if name == "remove":
        return _remove(doc, tokens)
    if name == "replace":
        return _replace(doc, tokens, copy.deepcopy(_require(op, index, "value")))
    if name == "test":
        expected = _require(op, index, "value")
        actual = _get(doc, tokens)
        if not _json_equal(actual, expected):
            raise PatchTestFailedError(f"operation {index}: test failed at {path!r}")
        return doc

    # move / copy need a 'from' location.
    source = _require(op, index, "from")
    if not isinstance(source, str):
        raise JsonPatchError(f"operation {index}: 'from' must be a string")
    from_tokens = parse_pointer(source)

    if name == "copy":
        value = copy.deepcopy(_get(doc, from_tokens))
        return _add(doc, tokens, value)

    # name == "move"
    if _is_proper_prefix(from_tokens, tokens):
        raise JsonPatchError(
            f"operation {index}: cannot move {source!r} into its own descendant {path!r}"
        )
    value = _get(doc, from_tokens)
    doc = _remove(doc, from_tokens)
    return _add(doc, tokens, value)


def apply_patch(doc: Any, patch: list[dict]) -> Any:
    """Apply an RFC 6902 *patch* to *doc* and return the patched copy.

    The input *doc* and *patch* are never mutated. If any operation fails,
    a :class:`JsonPatchError` (or subclass) is raised and no partial result
    is returned, so callers keep their original document.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(doc)
    for index, op in enumerate(patch):
        if not isinstance(op, dict):
            raise JsonPatchError(f"operation {index}: must be an object")
        working = _apply_one(working, op, index)
    return working
