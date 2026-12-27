"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

``apply_patch`` never mutates its input: it works on a deep copy and returns
the patched copy, or raises :class:`JsonPatchError` leaving nothing changed.
"""

from __future__ import annotations

import copy
from typing import Any

__all__ = ["JsonPatchError", "parse_pointer", "resolve_pointer", "apply_patch"]

_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised for malformed pointers/patches or failed operations."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"invalid pointer {pointer!r}: must start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        i = 0
        while True:
            i = raw.find("~", i)
            if i < 0:
                break
            if raw[i + 1 : i + 2] not in ("0", "1"):
                raise JsonPatchError(f"invalid escape in pointer {pointer!r}")
            i += 2
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _index(token: str, length: int, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return length
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r}")
    idx = int(token)
    if idx > length or (idx == length and not allow_end):
        raise JsonPatchError(f"array index {idx} out of range")
    return idx


def _step(node: Any, token: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise JsonPatchError(f"missing key {token!r}")
        return node[token]
    if isinstance(node, list):
        return node[_index(token, len(node), False)]
    raise JsonPatchError(f"cannot traverse into scalar with {token!r}")


def _walk(doc: Any, tokens: list[str]) -> Any:
    node = doc
    for t in tokens:
        node = _step(node, t)
    return node


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` (not a copy)."""
    return _walk(doc, parse_pointer(pointer))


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


def _remove(doc: Any, tokens: list[str]) -> tuple[Any, Any]:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"missing key {last!r}")
        return doc, parent.pop(last)
    if isinstance(parent, list):
        return doc, parent.pop(_index(last, len(parent), False))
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
    return a == b


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = op.get("op")
    if name not in _OPS:
        raise JsonPatchError(f"unknown op {name!r}")
    if "path" not in op:
        raise JsonPatchError("missing 'path'")
    path = parse_pointer(op["path"])
    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError("missing 'value'")
    if name in ("move", "copy"):
        if "from" not in op:
            raise JsonPatchError("missing 'from'")
        src = parse_pointer(op["from"])

    if name == "add":
        return _add(doc, path, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(doc, path)[0]
    if name == "replace":
        _walk(doc, path)  # must exist
        if not path:
            return copy.deepcopy(op["value"])
        doc, _ = _remove(doc, path)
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
        raise JsonPatchError("cannot move a location into its own descendant")
    doc, value = _remove(doc, src)
    return _add(doc, path, value)


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply ``patch`` atomically; return a new document."""
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    work = copy.deepcopy(document)
    for n, op in enumerate(patch):
        try:
            work = _apply_one(work, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {n}: {exc}") from exc
    return work
