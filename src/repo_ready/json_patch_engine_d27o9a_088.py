"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

``apply_patch`` applies a list of operations (``add``, ``remove``, ``replace``,
``move``, ``copy``, ``test``) to a deep copy of the document.  The caller's
input is never mutated, and if any operation fails the working copy is simply
discarded, so the result is all-or-nothing: either a fully patched document is
returned or a :class:`JsonPatchError` is raised.

``parse_pointer`` implements RFC 6901 unescaping (``~1`` -> ``/`` and
``~0`` -> ``~``); any other ``~`` sequence is rejected.  Array indices must be
canonical non-negative integers (no signs, no leading zeros); ``-`` is only
valid as the end-of-array position for ``add``.  Only the standard library is
used.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "json_equal",
    "parse_pointer",
    "resolve_pointer",
]

_OPS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is syntactically invalid or does not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of an RFC 6901 pointer.

    ``""`` denotes the whole document and yields ``[]``.  Every other pointer
    must start with ``/``.  ``~1`` is decoded to ``/`` before ``~0`` is decoded
    to ``~``, as the RFC requires.  A ``~`` not followed by ``0`` or ``1`` is an
    error.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        tokens.append(_unescape(raw, pointer))
    return tokens


def _unescape(token: str, pointer: str) -> str:
    out = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            nxt = token[i + 1:i + 2]
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise JsonPointerError(f"invalid escape '~{nxt}' in pointer {pointer!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _index(token: str, container: list[Any], pointer: str, *, allow_end: bool) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in pointer {pointer!r}")
    idx = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if idx > limit:
        raise JsonPointerError(f"array index {idx} out of range in pointer {pointer!r}")
    return idx


def _step(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"key {token!r} not found in pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, container, pointer, allow_end=False)]
    raise JsonPointerError(f"cannot traverse scalar value at {token!r} in pointer {pointer!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` refers to inside ``document``.

    The document is only read, never modified.  The returned object is the
    one stored in the document, not a copy.
    """
    node = document
    for token in parse_pointer(pointer):
        node = _step(node, token, pointer)
    return node


def json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality where ``true`` is not equal to ``1``."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return a == b


def _parent_and_key(document: Any, pointer: str) -> tuple[Any, str]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPointerError("operation requires a non-root pointer")
    parent = document
    for token in tokens[:-1]:
        parent = _step(parent, token, pointer)
    return parent, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    if not parse_pointer(pointer):
        return value
    parent, key = _parent_and_key(document, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_index(key, parent, pointer, allow_end=True), value)
    else:
        raise JsonPointerError(f"cannot add into scalar parent in pointer {pointer!r}")
    return document


def _remove(document: Any, pointer: str) -> Any:
    parent, key = _parent_and_key(document, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found in pointer {pointer!r}")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_index(key, parent, pointer, allow_end=False)]
    else:
        raise JsonPointerError(f"cannot remove from scalar parent in pointer {pointer!r}")
    return document


def _replace(document: Any, pointer: str, value: Any) -> Any:
    if not parse_pointer(pointer):
        return value
    parent, key = _parent_and_key(document, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found in pointer {pointer!r}")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_index(key, parent, pointer, allow_end=False)] = value
    else:
        raise JsonPointerError(f"cannot replace in scalar parent in pointer {pointer!r}")
    return document


def _check_structure(index: int, op: Any) -> None:
    where = f"operation {index}"
    if not isinstance(op, dict):
        raise JsonPatchError(f"{where} must be an object")
    name = op.get("op")
    if name not in _OPS:
        raise JsonPatchError(f"{where} has unknown op {name!r}")
    if not isinstance(op.get("path"), str):
        raise JsonPatchError(f"{where} ({name}) requires a string 'path'")
    if name in ("move", "copy") and not isinstance(op.get("from"), str):
        raise JsonPatchError(f"{where} ({name}) requires a string 'from'")
    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError(f"{where} ({name}) requires a 'value'")


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    ``document`` is deep-copied first, so the caller's object is never changed.
    If any operation fails, :class:`JsonPatchError` is raised and no partial
    result is returned (atomic rollback).
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    work = copy.deepcopy(document)
    for i, op in enumerate(patch):
        _check_structure(i, op)
        name = op["op"]
        path = op["path"]
        try:
            if name == "add":
                work = _add(work, path, copy.deepcopy(op["value"]))
            elif name == "remove":
                work = _remove(work, path)
            elif name == "replace":
                work = _replace(work, path, copy.deepcopy(op["value"]))
            elif name == "test":
                actual = resolve_pointer(work, path)
                if not json_equal(actual, op["value"]):
                    raise JsonPatchError(f"test failed at {path!r}")
            elif name in ("copy", "move"):
                src = op["from"]
                if name == "move" and _is_proper_prefix(src, path):
                    raise JsonPatchError(
                        f"cannot move {src!r} into its own descendant {path!r}"
                    )
                value = copy.deepcopy(resolve_pointer(work, src))
                if name == "move":
                    work = _remove(work, src)
                work = _add(work, path, value)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {i} ({name}) failed: {exc}") from exc
    return work


def _is_proper_prefix(src: str, path: str) -> bool:
    s = parse_pointer(src)
    p = parse_pointer(path)
    return len(p) > len(s) and p[: len(s)] == s
