"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers."""

from __future__ import annotations

import copy
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "PatchTestError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a patch cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed or unresolvable JSON Pointers."""


class PatchTestError(JsonPatchError):
    """Raised when a ``test`` operation fails."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        i = raw.find("~")
        while i != -1:
            if raw[i + 1 : i + 2] not in ("0", "1"):
                raise JsonPointerError(f"invalid escape in pointer: {pointer!r}")
            i = raw.find("~", i + 2)
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _index(token: str, length: int, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return length
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index: {token!r}")
    idx = int(token)
    if idx > length or (idx == length and not allow_end):
        raise JsonPointerError(f"array index out of range: {token!r}")
    return idx


def _step(node: Any, token: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise JsonPointerError(f"missing key: {token!r}")
        return node[token]
    if isinstance(node, list):
        return node[_index(token, len(node), False)]
    raise JsonPointerError(f"cannot traverse into scalar at {token!r}")


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` (not a copy)."""
    node = doc
    for token in parse_pointer(pointer):
        node = _step(node, token)
    return node


def _parent(doc: Any, tokens: list[str]) -> Any:
    node = doc
    for token in tokens[:-1]:
        node = _step(node, token)
    return node


def _add(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = _parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_index(last, len(parent), True), value)
    else:
        raise JsonPointerError(f"parent is not a container: {pointer!r}")
    return doc


def _remove(doc: Any, pointer: str) -> tuple[Any, Any]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"missing key: {last!r}")
        return doc, parent.pop(last)
    if isinstance(parent, list):
        return doc, parent.pop(_index(last, len(parent), False))
    raise JsonPointerError(f"parent is not a container: {pointer!r}")


def _require(op: dict, key: str) -> Any:
    if key not in op:
        raise JsonPatchError(f"operation missing {key!r}: {op!r}")
    return op[key]


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = _require(op, "op")
    if name not in _OPS:
        raise JsonPatchError(f"unknown operation: {name!r}")
    path = _require(op, "path")
    dst_tokens = parse_pointer(path)
    if name in ("add", "replace", "test"):
        value = copy.deepcopy(_require(op, "value"))
    if name == "add":
        return _add(doc, path, value)
    if name == "remove":
        return _remove(doc, path)[0]
    if name == "replace":
        resolve_pointer(doc, path)
        if not dst_tokens:
            return value
        doc, _ = _remove(doc, path)
        return _add(doc, path, value)
    if name == "test":
        current = resolve_pointer(doc, path)
        if current != value or type(current) is not type(value):
            raise PatchTestError(f"test failed at {path!r}")
        return doc
    src = _require(op, "from")
    src_tokens = parse_pointer(src)
    if name == "copy":
        return _add(doc, path, copy.deepcopy(resolve_pointer(doc, src)))
    # move
    if src_tokens == dst_tokens:
        resolve_pointer(doc, src)
        return doc
    if dst_tokens[: len(src_tokens)] == src_tokens:
        raise JsonPatchError("cannot move a location into its own descendant")
    doc, moved = _remove(doc, src)
    return _add(doc, path, moved)


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Apply ``patch`` to a deep copy of ``document`` atomically.

    The input is never mutated; on any failure the error propagates and
    the caller's document is untouched.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    doc = copy.deepcopy(document)
    for op in patch:
        doc = _apply_one(doc, op)
    return doc
