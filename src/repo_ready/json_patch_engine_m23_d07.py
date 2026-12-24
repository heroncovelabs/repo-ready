"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers."""

from __future__ import annotations

import copy
from typing import Any

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised for invalid pointers, invalid operations or failed operations."""


def parse_pointer(pointer: str) -> list[str]:
    """Parse an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"invalid JSON Pointer: {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        i = raw.find("~")
        while i != -1:
            if raw[i + 1 : i + 2] not in ("0", "1"):
                raise JsonPatchError(f"invalid escape in JSON Pointer: {pointer!r}")
            i = raw.find("~", i + 2)
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def escape_token(token: str) -> str:
    """Escape a single reference token."""
    return token.replace("~", "~0").replace("/", "~1")


def _index(token: str, length: int, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return length
    if not (token.isascii() and token.isdigit()) or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index: {token!r}")
    idx = int(token)
    if idx > length or (idx == length and not allow_end):
        raise JsonPatchError(f"array index out of range: {token!r}")
    return idx


def _get_child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"missing key: {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, len(container), False)]
    raise JsonPatchError(f"cannot traverse into scalar at {token!r}")


def _resolve(doc: Any, tokens: list[str]) -> Any:
    cur = doc
    for t in tokens:
        cur = _get_child(cur, t)
    return cur


def _parent(doc: Any, tokens: list[str]) -> Any:
    try:
        parent = _resolve(doc, tokens[:-1])
    except JsonPatchError as exc:
        raise JsonPatchError(f"missing parent: {exc}") from exc
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError("parent is not a container")
    return parent


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    else:
        parent.insert(_index(last, len(parent), True), value)
    return doc


def _remove(doc: Any, tokens: list[str]) -> tuple[Any, Any]:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"missing key: {last!r}")
        return doc, parent.pop(last)
    return doc, parent.pop(_index(last, len(parent), False))


def _strict_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(_strict_equal(a[k], b[k]) for k in a)
        )
    if isinstance(a, list):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and all(_strict_equal(x, y) for x, y in zip(a, b))
        )
    if isinstance(b, (dict, list)):
        return False
    return a == b


def _need(op: dict, key: str) -> Any:
    if key not in op:
        raise JsonPatchError(f"operation missing {key!r}")
    return op[key]


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = _need(op, "op")
    if name not in OPERATIONS:
        raise JsonPatchError(f"unknown operation: {name!r}")
    path = parse_pointer(_need(op, "path"))
    if name in ("add", "replace", "test"):
        value = copy.deepcopy(_need(op, "value"))
    if name == "add":
        return _add(doc, path, value)
    if name == "remove":
        return _remove(doc, path)[0]
    if name == "replace":
        if not path:
            return value
        parent = _parent(doc, path)
        _get_child(parent, path[-1])
        if isinstance(parent, dict):
            parent[path[-1]] = value
        else:
            parent[_index(path[-1], len(parent), False)] = value
        return doc
    if name == "test":
        if not _strict_equal(_resolve(doc, path), value):
            raise JsonPatchError("test operation failed")
        return doc
    src = parse_pointer(_need(op, "from"))
    if name == "copy":
        return _add(doc, path, copy.deepcopy(_resolve(doc, src)))
    # move
    _resolve(doc, src)
    if src == path:
        return doc
    if len(path) > len(src) and path[: len(src)] == src:
        raise JsonPatchError("cannot move a location into its own descendant")
    doc, value = _remove(doc, src)
    return _add(doc, path, value)


def apply_patch(document: Any, patch: list) -> Any:
    """Apply ``patch`` atomically; return a new document, input untouched."""
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    doc = copy.deepcopy(document)
    for i, op in enumerate(patch):
        try:
            doc = _apply_one(doc, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {i} failed: {exc}") from exc
    return doc


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return a deep copy of the value at ``pointer``."""
    return copy.deepcopy(_resolve(document, parse_pointer(pointer)))
