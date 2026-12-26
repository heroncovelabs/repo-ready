"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` never mutates the caller's document or patch. It works on a
deep copy and only returns that copy when every operation succeeds, so any
failure (including a failed ``test`` operation) leaves the original untouched
and produces no partial result: the rollback is atomic by construction.

JSON Pointer rules enforced here:

* a pointer is either ``""`` (the whole document) or starts with ``/``;
* ``~1`` unescapes to ``/`` and ``~0`` to ``~``; any other ``~`` sequence is
  rejected;
* array tokens must be ``0`` or a decimal number without leading zeros;
  ``-`` addresses the position past the end and is only valid for ``add``.

Only the standard library is used.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "PointerError",
    "PatchOperationError",
    "PatchTestFailed",
    "escape_token",
    "unescape_token",
    "parse_pointer",
    "get_value",
    "json_equal",
    "apply_patch",
]

_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_VALID_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(Exception):
    """Base class for all JSON Patch and JSON Pointer errors."""


class PointerError(JsonPatchError):
    """A JSON Pointer is syntactically invalid or does not resolve."""


class PatchOperationError(JsonPatchError):
    """A patch document or one of its operations is invalid."""


class PatchTestFailed(JsonPatchError):
    """A ``test`` operation compared unequal values."""


def escape_token(token: str) -> str:
    """Escape a reference token: ``~`` becomes ``~0`` and ``/`` becomes ``~1``."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token, rejecting malformed ``~`` sequences."""
    out = []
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
                raise PointerError(f"invalid escape '~{nxt}' in token {token!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: Any) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise PointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(t) for t in pointer[1:].split("/")]


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    """Validate an array token and return its integer index."""
    if token == "-":
        if allow_end:
            return length
        raise PointerError("'-' index is only valid for 'add'")
    if not _INDEX_RE.match(token):
        raise PointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise PointerError(f"array index {index} out of range")
    return index


def _child(container: Any, token: str, *, allow_end: bool = False) -> Any:
    """Return the child of ``container`` addressed by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise PointerError(f"key {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), allow_end=allow_end)]
    raise PointerError(f"cannot traverse into {type(container).__name__} at {token!r}")


def get_value(doc: Any, pointer: str) -> Any:
    """Resolve ``pointer`` against ``doc`` without mutating it."""
    node = doc
    for token in parse_pointer(pointer):
        node = _child(node, token)
    return node


def json_equal(a: Any, b: Any) -> bool:
    """JSON equality where booleans never equal numbers (``True != 1``)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if type(a) is not type(b):
        return False
    return a == b


def _is_proper_prefix(prefix: list[str], tokens: list[str]) -> bool:
    return len(prefix) < len(tokens) and tokens[: len(prefix)] == prefix


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = doc
    for token in tokens[:-1]:
        parent = _child(parent, token)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(last, len(parent), allow_end=True), value)
    else:
        raise PointerError(f"cannot add into {type(parent).__name__}")
    return doc


def _remove(doc: Any, tokens: list[str]) -> tuple[Any, Any]:
    """Remove the value at ``tokens``; return ``(new_doc, removed_value)``."""
    if not tokens:
        raise PatchOperationError("cannot remove the document root")
    parent = doc
    for token in tokens[:-1]:
        parent = _child(parent, token)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PointerError(f"key {last!r} not found")
        return doc, parent.pop(last)
    if isinstance(parent, list):
        index = _array_index(last, len(parent), allow_end=False)
        return doc, parent.pop(index)
    raise PointerError(f"cannot remove from {type(parent).__name__}")


def _replace(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    doc, _ = _remove(doc, tokens)
    return _add(doc, tokens, value)


def _require(op: dict, key: str) -> Any:
    if key not in op:
        raise PatchOperationError(f"operation {op.get('op')!r} requires {key!r}")
    return op[key]


def apply_patch(doc: Any, patch: Any) -> Any:
    """Apply an RFC 6902 ``patch`` to ``doc`` and return the patched copy.

    The inputs are never mutated. If any operation fails, a
    :class:`JsonPatchError` subclass is raised and no result is returned,
    so the caller's document is unchanged.
    """
    if not isinstance(patch, list):
        raise PatchOperationError("patch must be a list of operations")
    result = copy.deepcopy(doc)
    for index, op in enumerate(patch):
        try:
            result = _apply_one(result, op)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise PatchOperationError("each operation must be an object")
    name = _require(op, "op")
    if name not in _VALID_OPS:
        raise PatchOperationError(f"unknown operation {name!r}")
    path = parse_pointer(_require(op, "path"))

    if name == "add":
        return _add(doc, path, copy.deepcopy(_require(op, "value")))
    if name == "replace":
        value = copy.deepcopy(_require(op, "value"))
        _child_exists(doc, path)
        return _replace(doc, path, value)
    if name == "remove":
        _child_exists(doc, path)
        new_doc, _ = _remove(doc, path)
        return new_doc
    if name == "test":
        expected = _require(op, "value")
        actual = get_value(doc, _join(path))
        if not json_equal(actual, expected):
            raise PatchTestFailed(f"test failed at {_join(path)!r}")
        return doc

    # move and copy both take a source location.
    source = parse_pointer(_require(op, "from"))
    if name == "move" and _is_proper_prefix(source, path):
        raise PatchOperationError("cannot move a location into its own descendant")
    _child_exists(doc, source)
    value = copy.deepcopy(get_value(doc, _join(source)))
    if name == "copy":
        return _add(doc, path, value)
    # move: remove source first, then add at the target path.
    doc, _ = _remove(doc, source)
    return _add(doc, path, value)


def _join(tokens: list[str]) -> str:
    return "".join("/" + escape_token(t) for t in tokens)


def _child_exists(doc: Any, tokens: list[str]) -> None:
    """Raise PointerError unless ``tokens`` resolves within ``doc``."""
    node = doc
    for token in tokens:
        node = _child(node, token)
