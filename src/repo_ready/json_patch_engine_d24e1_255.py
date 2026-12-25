"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

:func:`apply_patch` never mutates its inputs.  It works on a deep copy of the
document and returns the patched copy, so any failing operation leaves the
caller's document untouched (atomic rollback).

Pointers
--------
``~1`` decodes to ``/`` and ``~0`` decodes to ``~``; any other ``~`` sequence
is invalid.  Array indices must be canonical decimal integers (no sign, no
leading zeros) that address an existing element, except that ``add`` also
accepts the end-of-array token ``-``.
"""

from __future__ import annotations

import copy
import re
from typing import Any, List

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "PatchTestError",
    "unescape_token",
    "parse_pointer",
    "is_valid_pointer",
    "apply_patch",
]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_TILDE_RE = re.compile(r"~(?![01])")
_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a patch document or one of its operations is invalid."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


class PatchTestError(JsonPatchError):
    """Raised when a ``test`` operation finds a value that does not match."""


def unescape_token(token: str) -> str:
    """Decode one reference token (RFC 6901 section 4)."""
    if not isinstance(token, str):
        raise JsonPointerError("reference token must be a string")
    if _BAD_TILDE_RE.search(token):
        raise JsonPointerError(f"invalid escape sequence in token {token!r}")
    # ``~1`` must be decoded before ``~0`` so that ``~01`` becomes ``~1``.
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> List[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    The empty pointer ``""`` refers to the whole document and yields ``[]``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"JSON Pointer must start with '/': {pointer!r}")
    return [unescape_token(token) for token in pointer[1:].split("/")]


def is_valid_pointer(pointer: Any) -> bool:
    """Return True when ``pointer`` is a syntactically valid JSON Pointer."""
    try:
        parse_pointer(pointer)
    except JsonPointerError:
        return False
    return True


def _index(token: str, length: int, allow_end: bool) -> int:
    """Convert an array reference token to an index into a list of ``length``."""
    if allow_end and token == "-":
        return length
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, len(container), allow_end=False)]
    raise JsonPointerError(f"cannot traverse into scalar with token {token!r}")


def _get(document: Any, tokens: List[str]) -> Any:
    current = document
    for token in tokens:
        current = _child(current, token)
    return current


def _equal(left: Any, right: Any) -> bool:
    """JSON equality: booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _add(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _get(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_index(key, len(parent), allow_end=True), value)
    else:
        raise JsonPointerError("parent of add target is not a container")
    return document


def _remove(document: Any, tokens: List[str]) -> Any:
    if not tokens:
        raise JsonPointerError("cannot remove the whole document")
    parent = _get(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} does not exist")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_index(key, len(parent), allow_end=False)]
    else:
        raise JsonPointerError("parent of remove target is not a container")
    return document


def _replace(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    _get(document, tokens)  # the target must already exist
    return _add(_remove(document, tokens), tokens, value)


def _require_str(op: dict, name: str) -> str:
    if not isinstance(op.get(name), str):
        raise JsonPatchError(f"operation requires string member {name!r}")
    return op[name]


def _apply_op(document: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    kind = op.get("op")
    if kind not in _OPS:
        raise JsonPatchError(f"unknown operation {kind!r}")
    tokens = parse_pointer(_require_str(op, "path"))

    if kind in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError(f"{kind} operation requires 'value'")

    if kind == "add":
        return _add(document, tokens, copy.deepcopy(op["value"]))
    if kind == "remove":
        return _remove(document, tokens)
    if kind == "replace":
        return _replace(document, tokens, copy.deepcopy(op["value"]))
    if kind == "test":
        if not _equal(_get(document, tokens), op["value"]):
            raise PatchTestError(f"test failed at {op['path']!r}")
        return document

    from_tokens = parse_pointer(_require_str(op, "from"))
    if kind == "copy":
        value = copy.deepcopy(_get(document, from_tokens))
        return _add(document, tokens, value)

    # move
    if len(tokens) > len(from_tokens) and tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError("cannot move a location into its own descendant")
    value = _get(document, from_tokens)  # the source must exist
    if tokens == from_tokens:
        return document
    document = _remove(document, from_tokens)
    return _add(document, tokens, value)


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply an RFC 6902 ``patch`` (a list of operations) to ``document``.

    Returns the patched document as a new object.  The inputs are never
    mutated; if any operation fails, a :class:`JsonPatchError` (or subclass)
    is raised and no partial result escapes.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for op in patch:
        result = _apply_op(result, op)
    return result
