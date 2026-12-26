"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

The public entry point is :func:`apply_patch`. It never mutates its inputs:
every operation runs against a deep copy of the document, and the copy is
returned only when all operations succeed. Any failure raises
:class:`JSONPatchError` and leaves the caller's document untouched (atomic
rollback).
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JSONPatchError",
    "JSONPointerError",
    "JSONPatchTestFailed",
    "parse_pointer",
    "escape_token",
    "unescape_token",
    "resolve_pointer",
    "apply_patch",
]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JSONPatchError(ValueError):
    """Base error for invalid patches or failed operations."""


class JSONPointerError(JSONPatchError):
    """Invalid RFC 6901 pointer syntax or unresolvable pointer target."""


class JSONPatchTestFailed(JSONPatchError):
    """A ``test`` operation compared unequal values."""


# ---------------------------------------------------------------- pointers

def escape_token(token: str) -> str:
    """Escape a reference token per RFC 6901 (``~`` -> ``~0``, ``/`` -> ``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token. ``~1`` -> ``/`` and ``~0`` -> ``~``, in that order."""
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
                raise JSONPointerError(f"invalid escape '~{nxt}' in token {token!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` denotes the whole document and yields ``[]``. A non-empty pointer
    must begin with ``/``.
    """
    if not isinstance(pointer, str):
        raise JSONPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JSONPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _check_index(token: str, length: int, pointer: str) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JSONPointerError(f"invalid array index {token!r} in {pointer!r}")
    idx = int(token)
    if idx >= length:
        raise JSONPointerError(f"array index {idx} out of range in {pointer!r}")
    return idx


def _get_child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JSONPointerError(f"missing key {token!r} in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_check_index(token, len(container), pointer)]
    raise JSONPointerError(f"cannot traverse scalar at {token!r} in {pointer!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value addressed by ``pointer`` within ``document``."""
    value = document
    for token in parse_pointer(pointer):
        value = _get_child(value, token, pointer)
    return value


# ---------------------------------------------------------------- equality

def _json_equal(a: Any, b: Any) -> bool:
    """JSON equality: booleans never equal numbers, containers compare deeply."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    return a == b


# ---------------------------------------------------------------- mutators

def _parent_and_key(doc: Any, pointer: str) -> tuple[Any, str]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JSONPointerError("operation requires a non-root path")
    parent = doc
    for token in tokens[:-1]:
        parent = _get_child(parent, token, pointer)
    return parent, tokens[-1]


def _add(doc: Any, pointer: str, value: Any) -> Any:
    if not parse_pointer(pointer):
        return value  # replacing the whole document
    parent, key = _parent_and_key(doc, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            if not _INDEX_RE.fullmatch(key):
                raise JSONPointerError(f"invalid array index {key!r} in {pointer!r}")
            idx = int(key)
            if idx > len(parent):
                raise JSONPointerError(f"array index {idx} out of range in {pointer!r}")
            parent.insert(idx, value)
    else:
        raise JSONPointerError(f"parent of {pointer!r} is a scalar")
    return doc


def _remove(doc: Any, pointer: str) -> Any:
    if not parse_pointer(pointer):
        raise JSONPatchError("cannot remove the document root")
    parent, key = _parent_and_key(doc, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JSONPointerError(f"missing key {key!r} in {pointer!r}")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_check_index(key, len(parent), pointer)]
    else:
        raise JSONPointerError(f"parent of {pointer!r} is a scalar")
    return doc


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    if not parse_pointer(pointer):
        return value
    parent, key = _parent_and_key(doc, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JSONPointerError(f"missing key {key!r} in {pointer!r}")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_check_index(key, len(parent), pointer)] = value
    else:
        raise JSONPointerError(f"parent of {pointer!r} is a scalar")
    return doc


def _test(doc: Any, pointer: str, value: Any) -> Any:
    actual = resolve_pointer(doc, pointer)
    if not _json_equal(actual, value):
        raise JSONPatchTestFailed(f"test failed at {pointer!r}")
    return doc


def _check_not_descendant(src: str, dst: str) -> None:
    src_tokens = parse_pointer(src)
    dst_tokens = parse_pointer(dst)
    if len(dst_tokens) > len(src_tokens) and dst_tokens[: len(src_tokens)] == src_tokens:
        raise JSONPatchError(f"cannot move {src!r} into its own descendant {dst!r}")


# ---------------------------------------------------------------- driver

def _require_str(op: dict, field: str, index: int) -> str:
    if field not in op:
        raise JSONPatchError(f"operation {index} is missing '{field}'")
    if not isinstance(op[field], str):
        raise JSONPatchError(f"operation {index} '{field}' must be a string")
    return op[field]


def _apply_one(doc: Any, op: Any, index: int) -> Any:
    if not isinstance(op, dict):
        raise JSONPatchError(f"operation {index} must be an object")
    name = op.get("op")
    if name not in _OPS:
        raise JSONPatchError(f"operation {index} has unknown op {name!r}")
    path = _require_str(op, "path", index)

    if name in ("add", "replace", "test"):
        if "value" not in op:
            raise JSONPatchError(f"operation {index} ({name}) is missing 'value'")
        value = copy.deepcopy(op["value"])
        if name == "add":
            return _add(doc, path, value)
        if name == "replace":
            return _replace(doc, path, value)
        return _test(doc, path, value)

    if name == "remove":
        return _remove(doc, path)

    src = _require_str(op, "from", index)
    if name == "move":
        if src != path:
            _check_not_descendant(src, path)
            value = resolve_pointer(doc, src)
            doc = _remove(doc, src)
            # ``value`` came from the document being edited; it is re-inserted
            # as-is because removal detached it from the tree.
            return _add(doc, path, value)
        resolve_pointer(doc, src)  # validates that the source exists
        return doc
    # copy
    value = copy.deepcopy(resolve_pointer(doc, src))
    return _add(doc, path, value)


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input ``document`` and ``patch`` are never mutated. If any operation
    fails, a :class:`JSONPatchError` (or subclass) is raised and no partial
    result is returned, so the caller's document is unchanged.
    """
    if not isinstance(patch, list):
        raise JSONPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        working = _apply_one(working, op, index)
    return working
