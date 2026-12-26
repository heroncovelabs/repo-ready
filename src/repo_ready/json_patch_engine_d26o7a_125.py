"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

``apply_patch`` applies a list of JSON Patch operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) and returns a new document.  The
caller's document is never mutated: the patch is applied to a deep copy, so
any failure (including a failed ``test`` operation) simply discards the copy
and leaves the input untouched.  That is the atomic rollback guarantee.

JSON Pointers are validated strictly: ``~`` may only be followed by ``0`` or
``1``; array indices must be canonical non-negative integers (no sign, no
leading zeros) and must lie in range; ``-`` is only valid as the end-of-array
position for ``add``.  Parent containers must exist.  A ``move`` whose target
lies inside its own source is rejected.

Only the standard library is used.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "JsonPatchError",
    "JsonPatchTestError",
    "JsonPointerError",
    "apply_patch",
    "escape_token",
    "get_pointer",
    "parse_pointer",
    "unescape_token",
]

OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Base error for an invalid patch or a failed patch operation.

    ``index`` is the position of the failing operation in the patch, or
    ``None`` when the error was not tied to a specific operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message)
        self.index = index


class JsonPointerError(JsonPatchError):
    """An RFC 6901 pointer is malformed or does not resolve."""


class JsonPatchTestError(JsonPatchError):
    """A ``test`` operation compared unequal values."""


# ---------------------------------------------------------------------------
# JSON Pointer (RFC 6901)
# ---------------------------------------------------------------------------


def unescape_token(token: str) -> str:
    """Decode one reference token: ``~1`` -> ``/`` then ``~0`` -> ``~``.

    Raises :class:`JsonPointerError` for a ``~`` not followed by ``0`` or ``1``.
    """
    if not isinstance(token, str):
        raise JsonPointerError("pointer token must be a string")
    if re.search(r"~(?![01])", token):
        raise JsonPointerError(f"invalid escape in pointer token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def escape_token(token: str) -> str:
    """Encode a raw key for use as a reference token (``~`` first, then ``/``)."""
    return token.replace("~", "~0").replace("/", "~1")


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` denotes the whole document and yields ``[]``.  Any other pointer must
    start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"JSON Pointer must start with '/': {pointer!r}")
    return [unescape_token(part) for part in pointer[1:].split("/")]


def _array_index(token: str, length: int, *, allow_end: bool = False) -> int:
    """Validate an array reference token and return its integer index."""
    if allow_end and token == "-":
        return length
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range (length {length})")
    return index


def _step(container: Any, token: str, pointer: str) -> Any:
    """Return the child of ``container`` named by ``token``; it must exist."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"key {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container))]
    raise JsonPointerError(f"cannot descend into scalar at {pointer!r}")


def get_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` within ``document`` (not copied)."""
    value = document
    for token in parse_pointer(pointer):
        value = _step(value, token, pointer)
    return value


def _parent(document: Any, pointer: str) -> tuple[Any, str]:
    """Return ``(parent_container, last_token)`` for a non-root pointer."""
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPointerError("the root document has no parent")
    parent = document
    for token in tokens[:-1]:
        parent = _step(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return parent, tokens[-1]


# ---------------------------------------------------------------------------
# Operations (all mutate the working copy only)
# ---------------------------------------------------------------------------


def _add(document: Any, path: str, value: Any) -> Any:
    if path == "":
        return value
    parent, key = _parent(document, path)
    if isinstance(parent, dict):
        parent[key] = value
    else:
        parent.insert(_array_index(key, len(parent), allow_end=True), value)
    return document


def _remove(document: Any, path: str) -> Any:
    if path == "":
        raise JsonPointerError("cannot remove the root document")
    parent, key = _parent(document, path)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found in {path!r}")
        del parent[key]
    else:
        del parent[_array_index(key, len(parent))]
    return document


def _replace(document: Any, path: str, value: Any) -> Any:
    if path == "":
        return value
    parent, key = _parent(document, path)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found in {path!r}")
        parent[key] = value
    else:
        parent[_array_index(key, len(parent))] = value
    return document


def _is_proper_descendant(path: str, source: str) -> bool:
    """True when ``path`` lies strictly below ``source`` (token-wise)."""
    src = parse_pointer(source)
    dst = parse_pointer(path)
    return len(dst) > len(src) and dst[: len(src)] == src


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
    if a is None or isinstance(a, str):
        return type(a) is type(b) and a == b
    return False


def _apply_one(document: Any, op: Mapping[str, Any]) -> Any:
    name = op["op"]
    path = op["path"]
    if name == "add":
        return _add(document, path, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(document, path)
    if name == "replace":
        return _replace(document, path, copy.deepcopy(op["value"]))
    if name == "copy":
        value = copy.deepcopy(get_pointer(document, op["from"]))
        return _add(document, path, value)
    if name == "move":
        source = op["from"]
        if _is_proper_descendant(path, source):
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        value = get_pointer(document, source)
        document = _remove(document, source)
        return _add(document, path, value)
    if name == "test":
        actual = get_pointer(document, path)
        if not _json_equal(actual, op["value"]):
            raise JsonPatchTestError(f"test failed at {path!r}")
        return document
    raise JsonPatchError(f"unsupported operation {name!r}")  # pragma: no cover


def _validate_op(op: Any, index: int) -> None:
    if not isinstance(op, Mapping):
        raise JsonPatchError("patch operation must be an object", index)
    name = op.get("op")
    if name not in OPERATIONS:
        raise JsonPatchError(f"unknown or missing operation {name!r}", index)
    if not isinstance(op.get("path"), str):
        raise JsonPatchError(f"operation {name!r} requires a string 'path'", index)
    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError(f"operation {name!r} requires 'value'", index)
    if name in ("move", "copy") and not isinstance(op.get("from"), str):
        raise JsonPatchError(f"operation {name!r} requires a string 'from'", index)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]] | Iterable[Any]) -> Any:
    """Apply an RFC 6902 ``patch`` to ``document`` and return the result.

    The input is never modified.  The patch is all-or-nothing: if any operation
    fails, the exception propagates and no partial result is returned.  The
    raised :class:`JsonPatchError` carries the failing operation's ``index``.
    """
    if isinstance(patch, (str, bytes, Mapping)) or not isinstance(patch, Iterable):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            _validate_op(op, index)
            working = _apply_one(working, op)
        except JsonPatchError as exc:
            if exc.index is None:
                exc.index = index
            raise
    return working
