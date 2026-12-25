"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

:func:`apply_patch` never mutates the caller's document.  It works on a deep
copy and returns the patched copy, so any failure leaves the input untouched
(atomic rollback).  Pointers are validated before traversal: a token ``~`` must
be followed by ``0`` or ``1``; array indices must be ``0`` or a canonical
non-negative integer without leading zeros and must lie within bounds.

Supported operations: ``add``, ``remove``, ``replace``, ``move``, ``copy`` and
``test``.  ``move`` refuses to move a location into its own descendant.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "PatchTestFailed",
    "parse_pointer",
    "unescape_token",
    "apply_patch",
]

_OPS = ("add", "remove", "replace", "move", "copy", "test")
_VALID_TOKEN = re.compile(r"(?:[^~]|~[01])*")
_INDEX = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Raised when a patch cannot be applied; the input is left unchanged."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is syntactically invalid."""


class PatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match the target value."""


def unescape_token(token: str) -> str:
    """Decode one RFC 6901 reference token (``~1`` -> ``/``, ``~0`` -> ``~``)."""
    if not isinstance(token, str):
        raise JsonPointerError("reference token must be a string")
    if not _VALID_TOKEN.fullmatch(token):
        raise JsonPointerError(f"invalid escape sequence in token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    The empty string denotes the whole document and yields ``[]``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(token) for token in pointer[1:].split("/")]


def _index(token: str, length: int, allow_end: bool) -> int:
    if not _INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _resolve(root: Any, tokens: list[str]) -> Any:
    current = root
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"missing member {token!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_index(token, len(current), allow_end=False)]
        else:
            raise JsonPatchError(f"cannot traverse into scalar at {token!r}")
    return current


def _add(root: Any, path: str, value: Any) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        return value
    parent = _resolve(root, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_index(key, len(parent), allow_end=True), value)
    else:
        raise JsonPatchError("cannot add into a scalar value")
    return root


def _remove(root: Any, path: str) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _resolve(root, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"missing member {key!r}")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_index(key, len(parent), allow_end=False)]
    else:
        raise JsonPatchError("cannot remove from a scalar value")
    return root


def _replace(root: Any, path: str, value: Any) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        return value
    parent = _resolve(root, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"missing member {key!r}")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_index(key, len(parent), allow_end=False)] = value
    else:
        raise JsonPatchError("cannot replace inside a scalar value")
    return root


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[k], right[k]) for k in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right


def _test(root: Any, path: str, value: Any) -> Any:
    target = _resolve(root, parse_pointer(path))
    if not _json_equal(target, value):
        raise PatchTestFailed(f"test failed at {path!r}")
    return root


def _move(root: Any, source: str, path: str) -> Any:
    from_tokens = parse_pointer(source)
    to_tokens = parse_pointer(path)
    if len(to_tokens) > len(from_tokens) and to_tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError("cannot move a location into its own descendant")
    value = _resolve(root, from_tokens)
    root = _remove(root, source)
    return _add(root, path, value)


def _copy(root: Any, source: str, path: str) -> Any:
    value = copy.deepcopy(_resolve(root, parse_pointer(source)))
    return _add(root, path, value)


def _apply_one(root: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = op.get("op")
    if name not in _OPS:
        raise JsonPatchError(f"unsupported operation {name!r}")
    path = op.get("path")
    if not isinstance(path, str):
        raise JsonPatchError("operation 'path' must be a string")
    if name in ("add", "replace", "test"):
        if "value" not in op:
            raise JsonPatchError(f"operation {name!r} requires 'value'")
        value = copy.deepcopy(op["value"])
        if name == "add":
            return _add(root, path, value)
        if name == "replace":
            return _replace(root, path, value)
        return _test(root, path, value)
    if name == "remove":
        return _remove(root, path)
    source = op.get("from")
    if not isinstance(source, str):
        raise JsonPatchError(f"operation {name!r} requires string 'from'")
    if name == "move":
        return _move(root, source, path)
    return _copy(root, source, path)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input ``document`` and ``patch`` are never mutated.  If any operation
    fails, a :class:`JsonPatchError` (or subclass) is raised and no partial
    result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for position, op in enumerate(patch):
        try:
            result = _apply_one(result, op)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {position}: {exc}") from exc
    return result
