"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

``apply_patch`` works on a deep copy of the document, so the caller's input is
never mutated and any failing operation leaves no partial result behind: it
raises :class:`JsonPatchError` and the original document stays untouched.
Only the standard library is used.
"""

from __future__ import annotations

import copy
from typing import Any

__all__ = [
    "JsonPatchError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised for an invalid pointer, operation or failed patch."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"invalid JSON pointer: {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        i = raw.find("~")
        while i != -1:
            if raw[i + 1 : i + 2] not in ("0", "1"):
                raise JsonPatchError(f"invalid escape in pointer: {pointer!r}")
            i = raw.find("~", i + 2)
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


def _walk(doc: Any, tokens: list[str]) -> Any:
    cur = doc
    for tok in tokens:
        if isinstance(cur, dict):
            if tok not in cur:
                raise JsonPatchError(f"path not found: {tok!r}")
            cur = cur[tok]
        elif isinstance(cur, list):
            cur = cur[_index(tok, len(cur), False)]
        else:
            raise JsonPatchError(f"cannot traverse scalar at {tok!r}")
    return cur


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return a deep copy of the value ``pointer`` addresses in ``doc``."""
    return copy.deepcopy(_walk(doc, parse_pointer(pointer)))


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
            raise JsonPatchError(f"path not found: {last!r}")
        return doc, parent.pop(last)
    if isinstance(parent, list):
        return doc, parent.pop(_index(last, len(parent), False))
    raise JsonPatchError("parent is not a container")


def _need(op: dict, key: str) -> Any:
    if key not in op:
        raise JsonPatchError(f"operation missing {key!r}")
    return op[key]


def _same(a: Any, b: Any) -> bool:
    """JSON equality: bools are not numbers, containers compared deeply."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = op.get("op")
    if name not in _OPS:
        raise JsonPatchError(f"unknown op: {name!r}")
    path = parse_pointer(_need(op, "path"))
    if name == "add":
        return _add(doc, path, copy.deepcopy(_need(op, "value")))
    if name == "remove":
        return _remove(doc, path)[0]
    if name == "replace":
        value = copy.deepcopy(_need(op, "value"))
        if not path:
            return value
        _walk(doc, path)  # target must exist
        doc, _ = _remove(doc, path)
        return _add(doc, path, value)
    if name == "test":
        if not _same(_walk(doc, path), _need(op, "value")):
            raise JsonPatchError(f"test failed at {op['path']!r}")
        return doc
    src = parse_pointer(_need(op, "from"))
    if name == "copy":
        return _add(doc, path, copy.deepcopy(_walk(doc, src)))
    # move
    if src == path:
        _walk(doc, src)
        return doc
    if len(path) > len(src) and path[: len(src)] == src:
        raise JsonPatchError("cannot move a value into its own descendant")
    doc, value = _remove(doc, src)
    return _add(doc, path, value)


def apply_patch(doc: Any, patch: list) -> Any:
    """Apply ``patch`` to ``doc`` atomically and return the new document."""
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list")
    result = copy.deepcopy(doc)
    for op in patch:
        result = _apply_one(result, op)
    return result
