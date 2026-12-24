"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer traversal.

:func:`apply_patch` works on a deep copy of the input document, so the
caller's document is never mutated.  Operations run in order against that
copy; if any operation fails, the copy is discarded and a
:class:`JsonPatchError` is raised, which makes every patch atomic.

Pointers
--------
``""`` names the whole document.  Otherwise a pointer starts with ``/`` and
each token is unescaped with ``~1`` -> ``/`` and then ``~0`` -> ``~``.  Any
other ``~`` sequence is rejected.  Array indices must be ``0`` or a number
without leading zeros.  ``-`` is accepted only as the position past the last
element for ``add``.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
    "unescape_token",
]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"(?:[^~]|~[01])*")
_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(Exception):
    """Raised when a patch cannot be applied. The input is left unchanged."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed."""


def unescape_token(token: str) -> str:
    """Return a pointer token with ``~1`` and ``~0`` escapes decoded."""
    if not _ESCAPE_RE.fullmatch(token):
        raise JsonPointerError(f"invalid escape in pointer token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"JSON Pointer must start with '/': {pointer!r}")
    return [unescape_token(token) for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that *pointer* names inside *document*."""
    return _get(document, parse_pointer(pointer))


def _index(token: str, length: int, allow_end: bool) -> int:
    """Validate an array index token against a list of *length* items."""
    if allow_end and token == "-":
        return length
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length + 1 if allow_end else length
    if index >= limit:
        raise JsonPatchError(f"array index {index} is out of range")
    return index


def _child(container: Any, token: str) -> Any:
    """Return the member or element *token* of *container*."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"missing member {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, len(container), allow_end=False)]
    raise JsonPatchError("cannot traverse into a scalar value")


def _get(document: Any, tokens: list[str]) -> Any:
    node = document
    for token in tokens:
        node = _child(node, token)
    return node


def _existing_key(parent: Any, key: str) -> Any:
    """Check that *key* names an existing slot of *parent*; return its key."""
    _child(parent, key)
    if isinstance(parent, dict):
        return key
    return _index(key, len(parent), allow_end=False)


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _get(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_index(key, len(parent), allow_end=True), value)
    else:
        raise JsonPatchError("cannot add into a scalar value")
    return document


def _remove(document: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _get(document, tokens[:-1])
    del parent[_existing_key(parent, tokens[-1])]
    return document


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _get(document, tokens[:-1])
    parent[_existing_key(parent, tokens[-1])] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values; booleans never equal numbers."""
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


def _apply_op(document: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = op.get("op")
    if name not in _OPS:
        raise JsonPatchError(f"unknown operation {name!r}")
    path = op.get("path")
    if not isinstance(path, str):
        raise JsonPatchError("operation path must be a string")
    tokens = parse_pointer(path)

    if name in ("add", "replace", "test"):
        if "value" not in op:
            raise JsonPatchError(f"{name} requires a value")
        value = copy.deepcopy(op["value"])
        if name == "add":
            return _add(document, tokens, value)
        if name == "replace":
            return _replace(document, tokens, value)
        if not _json_equal(_get(document, tokens), value):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    if name == "remove":
        return _remove(document, tokens)

    source = op.get("from")
    if not isinstance(source, str):
        raise JsonPatchError(f"{name} requires a string 'from'")
    source_tokens = parse_pointer(source)
    if name == "copy":
        value = copy.deepcopy(_get(document, source_tokens))
        return _add(document, tokens, value)

    # move
    if tokens[: len(source_tokens)] == source_tokens and len(tokens) > len(source_tokens):
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    if tokens == source_tokens:
        _get(document, source_tokens)
        return document
    value = _get(document, source_tokens)
    document = _remove(document, source_tokens)
    return _add(document, tokens, value)


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply an RFC 6902 *patch* to *document* and return the new document.

    The input is never mutated.  If any operation fails, a
    :class:`JsonPatchError` is raised and no partial result escapes.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            result = _apply_op(result, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return result
