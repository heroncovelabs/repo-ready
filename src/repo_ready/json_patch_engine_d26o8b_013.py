"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

``apply_patch`` never mutates its inputs: it works on a deep copy of the
document and only returns that copy when every operation has succeeded. Any
failure raises, so the caller's document is left untouched (atomic rollback).
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "PatchTestFailedError",
    "unescape_token",
    "parse_pointer",
    "get_pointer",
    "apply_patch",
]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_TILDE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a patch document or one of its operations is invalid."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


class PatchTestFailedError(JsonPatchError):
    """Raised when a ``test`` operation does not match the target value."""


def unescape_token(token: str) -> str:
    """Unescape one reference token: ``~1`` -> ``/`` and ``~0`` -> ``~``."""
    if not isinstance(token, str):
        raise JsonPointerError("reference token must be a string")
    if _BAD_TILDE_RE.search(token):
        raise JsonPointerError(f"invalid escape sequence in token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    The empty string denotes the whole document and yields ``[]``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"JSON Pointer must start with '/': {pointer!r}")
    return [unescape_token(part) for part in pointer[1:].split("/")]


def _child_key(container: Any, token: str, end_allowed: bool = False) -> Any:
    """Translate a reference token into a dict key or list index."""
    if isinstance(container, dict):
        return token
    if isinstance(container, list):
        if token == "-" and end_allowed:
            return len(container)
        if not _INDEX_RE.fullmatch(token):
            raise JsonPointerError(f"invalid array index {token!r}")
        index = int(token)
        limit = len(container) if end_allowed else len(container) - 1
        if index > limit:
            raise JsonPointerError(f"array index {index} out of range")
        return index
    raise JsonPointerError("cannot traverse into a scalar value")


def _get(doc: Any, tokens: list[str]) -> Any:
    node = doc
    for token in tokens:
        key = _child_key(node, token)
        if isinstance(node, dict) and key not in node:
            raise JsonPointerError(f"path not found: {token!r}")
        node = node[key]
    return node


def get_pointer(doc: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` addresses inside ``doc``."""
    return _get(doc, parse_pointer(pointer))


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _get(doc, tokens[:-1])
    key = _child_key(parent, tokens[-1], end_allowed=True)
    if isinstance(parent, list):
        parent.insert(key, value)
    else:
        parent[key] = value
    return doc


def _replace(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _get(doc, tokens[:-1])
    key = _child_key(parent, tokens[-1])
    if isinstance(parent, dict) and key not in parent:
        raise JsonPointerError(f"path not found: {tokens[-1]!r}")
    parent[key] = value
    return doc


def _take(doc: Any, tokens: list[str]) -> Any:
    """Remove the value at ``tokens`` from ``doc`` in place and return it."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _get(doc, tokens[:-1])
    key = _child_key(parent, tokens[-1])
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"path not found: {tokens[-1]!r}")
        return parent.pop(key)
    return parent.pop(key)


def _json_equal(a: Any, b: Any) -> bool:
    """Equality with JSON semantics: booleans never equal numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    return type(a) is type(b) and a == b


def _required(op: dict, name: str) -> Any:
    if name not in op:
        raise JsonPatchError(f"operation {op.get('op')!r} requires '{name}'")
    return op[name]


def _apply_op(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = op.get("op")
    if not isinstance(name, str):
        raise JsonPatchError("operation 'op' must be a string")
    path = op.get("path")
    if not isinstance(path, str):
        raise JsonPatchError("operation 'path' must be a string")
    tokens = parse_pointer(path)

    if name == "add":
        return _add(doc, tokens, copy.deepcopy(_required(op, "value")))
    if name == "remove":
        _take(doc, tokens)
        return doc
    if name == "replace":
        return _replace(doc, tokens, copy.deepcopy(_required(op, "value")))
    if name in ("move", "copy"):
        source = _required(op, "from")
        if not isinstance(source, str):
            raise JsonPatchError("operation 'from' must be a string")
        from_tokens = parse_pointer(source)
        if name == "move":
            if len(tokens) > len(from_tokens) and tokens[: len(from_tokens)] == from_tokens:
                raise JsonPatchError("cannot move a location into its own descendant")
            value = _take(doc, from_tokens)
            return _add(doc, tokens, value)
        value = copy.deepcopy(_get(doc, from_tokens))
        return _add(doc, tokens, value)
    if name == "test":
        expected = _required(op, "value")
        actual = _get(doc, tokens)
        if not _json_equal(actual, expected):
            raise PatchTestFailedError(f"test failed at {path!r}")
        return doc
    raise JsonPatchError(f"unknown operation {name!r}")


def apply_patch(document: Any, patch: list) -> Any:
    """Apply an RFC 6902 patch and return the patched copy.

    The input ``document`` and ``patch`` are never modified. If any operation
    fails, the exception propagates and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for op in patch:
        result = _apply_op(result, op)
    return result
