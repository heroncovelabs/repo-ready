"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

:func:`apply_patch` works on a deep copy, so the caller's document is never
mutated and a failing operation leaves nothing half-applied.
"""

from __future__ import annotations

import copy
from typing import Any

_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised for an invalid or unresolvable JSON Pointer."""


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
    if not (token.isascii() and token.isdigit()) or (len(token) > 1 and token[0] == "0"):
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
    raise JsonPointerError(f"cannot traverse into scalar with {token!r}")


def _resolve(doc: Any, tokens: list[str]) -> Any:
    node = doc
    for t in tokens:
        node = _step(node, t)
    return node


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return a deep copy of the value at ``pointer``."""
    return copy.deepcopy(_resolve(doc, parse_pointer(pointer)))


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_index(last, len(parent), True), value)
    else:
        raise JsonPointerError("parent is not a container")
    return doc


def _remove(doc: Any, tokens: list[str]) -> tuple[Any, Any]:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _resolve(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"missing key: {last!r}")
        return doc, parent.pop(last)
    if isinstance(parent, list):
        return doc, parent.pop(_index(last, len(parent), False))
    raise JsonPointerError("parent is not a container")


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
        raise JsonPatchError(f"unknown op: {name!r}")
    if "path" not in op:
        raise JsonPatchError("operation missing 'path'")
    tokens = parse_pointer(op["path"])
    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError(f"{name} requires 'value'")
    if name in ("move", "copy") and "from" not in op:
        raise JsonPatchError(f"{name} requires 'from'")

    if name == "add":
        return _add(doc, tokens, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(doc, tokens)[0]
    if name == "replace":
        _resolve(doc, tokens)
        if not tokens:
            return copy.deepcopy(op["value"])
        doc, _ = _remove(doc, tokens)
        return _add(doc, tokens, copy.deepcopy(op["value"]))
    if name == "test":
        if not _equal(_resolve(doc, tokens), op["value"]):
            raise JsonPatchError(f"test failed at {op['path']!r}")
        return doc
    src = parse_pointer(op["from"])
    value = _resolve(doc, src)
    if name == "copy":
        return _add(doc, tokens, copy.deepcopy(value))
    # move
    if src == tokens:
        return doc
    if len(tokens) > len(src) and tokens[: len(src)] == src:
        raise JsonPatchError("cannot move a value into its own descendant")
    doc, value = _remove(doc, src)
    return _add(doc, tokens, value)


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply ``patch`` atomically; return the new document.

    The input document is never mutated. Any failure raises
    :class:`JsonPatchError` and yields no result.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    doc = copy.deepcopy(document)
    for op in patch:
        doc = _apply_one(doc, op)
    return doc
