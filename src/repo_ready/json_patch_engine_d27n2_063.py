"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers."""

from __future__ import annotations

import copy
from typing import Any

__all__ = ["JsonPatchError", "parse_pointer", "resolve_pointer", "apply_patch"]

_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised for invalid patches, pointers or failed operations."""


def parse_pointer(pointer: Any) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"invalid JSON Pointer: {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        i = 0
        while i < len(raw):
            if raw[i] == "~" and (i + 1 >= len(raw) or raw[i + 1] not in "01"):
                raise JsonPatchError(f"invalid escape in JSON Pointer: {pointer!r}")
            i += 1
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _index(token: str, length: int, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return length
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index: {token!r}")
    idx = int(token)
    if idx > length or (idx == length and not allow_end):
        raise JsonPatchError(f"array index out of range: {token!r}")
    return idx


def _step(node: Any, token: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise JsonPatchError(f"missing key: {token!r}")
        return node[token]
    if isinstance(node, list):
        return node[_index(token, len(node), False)]
    raise JsonPatchError(f"cannot traverse into scalar with {token!r}")


def _walk(doc: Any, tokens: list[str]) -> Any:
    node = doc
    for token in tokens:
        node = _step(node, token)
    return node


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return a deep copy of the value at ``pointer``."""
    return copy.deepcopy(_walk(document, parse_pointer(pointer)))


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_index(last, len(parent), True), value)
    else:
        raise JsonPatchError("parent is not a container")
    return doc


def _remove(doc: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"missing key: {last!r}")
        return parent.pop(last)
    if isinstance(parent, list):
        return parent.pop(_index(last, len(parent), False))
    raise JsonPatchError("parent is not a container")


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return type(a) in (int, float) and type(b) in (int, float) and a == b or (
        type(a) is type(b) and a == b
    )


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = op.get("op")
    if name not in _OPS:
        raise JsonPatchError(f"unknown op: {name!r}")
    if "path" not in op:
        raise JsonPatchError("operation missing 'path'")
    path = parse_pointer(op["path"])
    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError(f"{name} requires 'value'")
    if name in ("move", "copy"):
        if "from" not in op:
            raise JsonPatchError(f"{name} requires 'from'")
        src = parse_pointer(op["from"])

    if name == "add":
        return _add(doc, path, copy.deepcopy(op["value"]))
    if name == "remove":
        _remove(doc, path)
        return doc
    if name == "replace":
        _walk(doc, path)  # target must exist
        if not path:
            return copy.deepcopy(op["value"])
        _remove(doc, path)
        return _add(doc, path, copy.deepcopy(op["value"]))
    if name == "test":
        if not _equal(_walk(doc, path), op["value"]):
            raise JsonPatchError(f"test failed at {op['path']!r}")
        return doc
    if name == "copy":
        return _add(doc, path, copy.deepcopy(_walk(doc, src)))
    # move
    if src == path:
        _walk(doc, src)
        return doc
    if len(path) > len(src) and path[: len(src)] == src:
        raise JsonPatchError("cannot move a value into its own descendant")
    value = _remove(doc, src)
    return _add(doc, path, value)


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply ``patch`` atomically; return a new document.

    The input document is never mutated; on any failure
    JsonPatchError is raised and nothing is changed.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    work = copy.deepcopy(document)
    for op in patch:
        work = _apply_one(work, op)
    return work
