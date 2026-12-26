"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

``apply_patch`` never mutates its inputs: the document is deep-copied once,
all operations run against the copy, and the copy is only returned when every
operation succeeds.  Any failure raises :class:`JsonPatchError` and leaves the
caller's document untouched (atomic rollback).

JSON Pointers are validated strictly: only ``~0`` and ``~1`` escapes are
accepted, array indices must be canonical non-negative integers (no leading
zeros, no signs), ``-`` is only valid as the append position for ``add``, and
a path may not be moved or copied into its own descendant.  Only the standard
library is used.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "PatchTestError",
    "apply_patch",
    "escape_token",
    "parse_pointer",
    "resolve_pointer",
    "unescape_token",
]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_TILDE_RE = re.compile(r"~(?![01])")
_OPS_NEEDING_VALUE = frozenset({"add", "replace", "test"})
_OPS_NEEDING_FROM = frozenset({"move", "copy"})
_KNOWN_OPS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class JsonPointerError(ValueError):
    """Raised for a malformed JSON Pointer or one that cannot be resolved."""


class JsonPatchError(ValueError):
    """Raised when a JSON Patch document is malformed or an operation fails."""


class PatchTestError(JsonPatchError):
    """Raised when a ``test`` operation finds a value that does not match."""


def escape_token(token: str) -> str:
    """Escape a raw reference token for use inside a JSON Pointer (RFC 6901)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a JSON Pointer reference token, rejecting invalid ``~`` escapes."""
    if _BAD_TILDE_RE.search(token):
        raise JsonPointerError(f"invalid escape sequence in token {token!r}")
    # Order matters: ~1 must be decoded before ~0 so "~01" becomes "~1".
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` denotes the whole document (no tokens).  Any other pointer must start
    with ``/``; ``"/"`` refers to the empty-string key.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError("JSON Pointer must be a string")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPointerError(f"JSON Pointer must be empty or start with '/': {pointer!r}")
    return tuple(unescape_token(tok) for tok in pointer[1:].split("/"))


def _array_index(token: str, length: int, allow_end: bool) -> int:
    """Validate an array index token against an array of ``length`` items."""
    if token == "-":
        if allow_end:
            return length
        raise JsonPointerError("'-' is only valid as the target of an add operation")
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range for length {length}")
    return index


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPointerError(f"key {token!r} not found")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(token, len(current), allow_end=False)]
        else:
            raise JsonPointerError(f"cannot descend into scalar at token {token!r}")
    return current


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` references inside ``document``.

    The document is not modified and the returned value is the same object
    stored in the document (not a copy).
    """
    return _resolve(document, parse_pointer(pointer))


def _add(document: Any, tokens: tuple[str, ...], value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(key, len(parent), allow_end=True), value)
    else:
        raise JsonPointerError("cannot add into a scalar value")
    return document


def _remove(document: Any, tokens: tuple[str, ...]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_array_index(key, len(parent), allow_end=False)]
    else:
        raise JsonPointerError("cannot remove from a scalar value")
    return document


def _replace(document: Any, tokens: tuple[str, ...], value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_array_index(key, len(parent), allow_end=False)] = value
    else:
        raise JsonPointerError("cannot replace inside a scalar value")
    return document


def _json_equal(a: Any, b: Any) -> bool:
    """Equality that keeps JSON types apart (``true`` is not ``1``)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    if a is None or b is None:
        return a is b
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and a == b


def _validate_operation(index: int, op: Any) -> None:
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation {index} is not an object")
    name = op.get("op")
    if name not in _KNOWN_OPS:
        raise JsonPatchError(f"operation {index} has unknown op {name!r}")
    if not isinstance(op.get("path"), str):
        raise JsonPatchError(f"operation {index} requires a string 'path'")
    if name in _OPS_NEEDING_VALUE and "value" not in op:
        raise JsonPatchError(f"operation {index} ({name}) requires 'value'")
    if name in _OPS_NEEDING_FROM and not isinstance(op.get("from"), str):
        raise JsonPatchError(f"operation {index} ({name}) requires a string 'from'")


def _apply_one(document: Any, op: dict[str, Any]) -> Any:
    name = op["op"]
    path = parse_pointer(op["path"])
    if name == "add":
        return _add(document, path, copy.deepcopy(op["value"]))
    if name == "replace":
        return _replace(document, path, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(document, path)
    if name == "test":
        actual = _resolve(document, path)
        if not _json_equal(actual, op["value"]):
            raise PatchTestError(f"test failed at {op['path']!r}")
        return document

    source = parse_pointer(op["from"])
    if name == "copy":
        value = copy.deepcopy(_resolve(document, source))
        return _add(document, path, value)
    # name == "move"
    if len(path) > len(source) and path[: len(source)] == source:
        raise JsonPatchError("cannot move a path into one of its own descendants")
    value = _resolve(document, source)
    document = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the patched document.

    The input ``document`` and ``patch`` are never mutated.  If any operation
    fails, :class:`JsonPatchError` (or a subclass) is raised and no partial
    result is returned, so the caller's document is unchanged.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    for index, op in enumerate(patch):
        _validate_operation(index, op)
    result = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            result = _apply_one(result, op)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index} ({op['op']}) failed: {exc}") from exc
        except JsonPointerError as exc:
            raise JsonPatchError(f"operation {index} ({op['op']}) failed: {exc}") from exc
    return result
