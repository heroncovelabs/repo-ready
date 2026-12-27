"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

Pure standard library.  :func:`apply_patch` never mutates its inputs: the
patch is applied to a deep copy of the document, and that copy is only
returned when every operation succeeds.  If any operation fails, the copy is
discarded, so the caller's document is left exactly as it was (atomic
rollback).

Supported operations: ``add``, ``remove``, ``replace``, ``move``, ``copy``
and ``test``.  Pointer tokens ``~1`` and ``~0`` are unescaped to ``/`` and
``~``; any other ``~`` sequence is rejected.  Array indices must be canonical
non-negative integers (no signs, no leading zeros); ``-`` is only valid as the
insertion point of ``add``.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "PatchOperationError",
    "PatchTestFailed",
    "apply_patch",
    "escape_token",
    "json_equal",
    "parse_pointer",
    "unescape_token",
]

_OPS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(Exception):
    """Base class for every error raised by this module."""


class JsonPointerError(JsonPatchError, ValueError):
    """A JSON Pointer is syntactically invalid or does not resolve."""


class PatchOperationError(JsonPatchError, ValueError):
    """A patch operation is malformed or cannot be applied."""


class PatchTestFailed(PatchOperationError):
    """A ``test`` operation compared unequal values."""


def escape_token(token: str) -> str:
    """Escape a reference token for use inside a JSON Pointer (``~``->``~0``, ``/``->``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape one reference token; ``~1`` becomes ``/`` and ``~0`` becomes ``~``."""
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
                raise JsonPointerError(f"invalid escape '~{nxt}' in token {token!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` refers to the whole document and yields ``[]``.  Any other pointer
    must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, not {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(part) for part in pointer[1:].split("/")]


def json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality where booleans never equal numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    if isinstance(a, (list, tuple, Mapping)) or isinstance(b, (list, tuple, Mapping)):
        return False
    return a == b


def _index(token: str, container: Sequence[Any], *, allow_end: bool) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    idx = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if idx > limit:
        raise JsonPointerError(f"array index {idx} out of range for length {len(container)}")
    return idx


def _child(container: Any, token: str) -> Any:
    if isinstance(container, Mapping):
        if token not in container:
            raise JsonPointerError(f"key {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, container, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into scalar with token {token!r}")


def _resolve(doc: Any, tokens: list[str]) -> Any:
    node = doc
    for token in tokens:
        node = _child(node, token)
    return node


def _parent_and_key(doc: Any, pointer: str) -> tuple[Any, str]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPointerError("operation requires a non-root path")
    parent = _resolve(doc, tokens[:-1])
    if not isinstance(parent, (Mapping, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return parent, tokens[-1]


def _get(doc: Any, pointer: str) -> Any:
    return _resolve(doc, parse_pointer(pointer))


def _add(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent, key = _parent_and_key(doc, pointer)
    if isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_index(key, parent, allow_end=True), value)
    else:
        parent[key] = value
    return doc


def _remove(doc: Any, pointer: str) -> Any:
    if not parse_pointer(pointer):
        raise PatchOperationError("cannot remove the document root")
    parent, key = _parent_and_key(doc, pointer)
    if isinstance(parent, list):
        del parent[_index(key, parent, allow_end=False)]
    else:
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found")
        del parent[key]
    return doc


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    if not parse_pointer(pointer):
        return value
    parent, key = _parent_and_key(doc, pointer)
    if isinstance(parent, list):
        parent[_index(key, parent, allow_end=False)] = value
    else:
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found")
        parent[key] = value
    return doc


def _require_str(op: Mapping[str, Any], field: str) -> str:
    if field not in op:
        raise PatchOperationError(f"missing '{field}'")
    if not isinstance(op[field], str):
        raise PatchOperationError(f"'{field}' must be a string")
    return op[field]


def _is_descendant_or_self(path: str, ancestor: str) -> bool:
    return path == ancestor or path.startswith(ancestor + "/")


def _apply_one(doc: Any, op: Any, index: int) -> Any:
    if not isinstance(op, Mapping):
        raise PatchOperationError("operation must be an object")
    name = op.get("op")
    if name not in _OPS:
        raise PatchOperationError(f"unknown op {name!r}")
    path = _require_str(op, "path")
    if name in ("add", "replace", "test"):
        if "value" not in op:
            raise PatchOperationError(f"operation ({name}) is missing 'value'")
        value = copy.deepcopy(op["value"])
    if name == "add":
        return _add(doc, path, value)
    if name == "remove":
        return _remove(doc, path)
    if name == "replace":
        _get(doc, path)  # target must exist
        return _replace(doc, path, value)
    if name == "test":
        actual = _get(doc, path)
        if not json_equal(actual, value):
            raise PatchTestFailed(f"test failed at {path!r}")
        return doc
    # move / copy
    src = _require_str(op, "from")
    if name == "move":
        if _is_descendant_or_self(path, src) and path != src:
            raise PatchOperationError(
                f"cannot move {src!r} into its own descendant {path!r}"
            )
        if path == src:
            _get(doc, src)
            return doc
        moved = _get(doc, src)
        doc = _remove(doc, src)
        return _add(doc, path, moved)
    # copy
    copied = copy.deepcopy(_get(doc, src))
    return _add(doc, path, copied)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Return a new document with the RFC 6902 ``patch`` applied.

    The input ``document`` and ``patch`` are never mutated.  If any operation
    fails, a :class:`JsonPatchError` subclass is raised and no partial result
    is returned, so the caller's document is unchanged.
    """
    if not isinstance(patch, (list, tuple)):
        raise PatchOperationError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            working = _apply_one(working, op, index)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index} failed: {exc}") from exc
    return working
