"""Apply RFC 6902 JSON Patch operations immutably using RFC 6901 pointers.

Supported operations: ``add``, ``remove``, ``replace`` and ``test``.  The input
document is never mutated; a deep copy is patched and returned.  Validation is
fail-closed: unknown operations, unknown members, malformed pointers and bad
array indexes raise :class:`PatchError`.
"""

import copy
from typing import Any, Dict, List, Sequence

__all__ = ["PatchError", "parse_pointer", "apply_patch"]

_OPS = ("add", "remove", "replace", "test")
_ALLOWED_KEYS = {
    "add": {"op", "path", "value"},
    "replace": {"op", "path", "value"},
    "test": {"op", "path", "value"},
    "remove": {"op", "path"},
}


class PatchError(ValueError):
    """Raised for invalid patches, pointers or failed operations."""


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise PatchError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PatchError(f"pointer must start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        i = 0
        while i < len(raw):
            if raw[i] == "~" and raw[i + 1 : i + 2] not in ("0", "1"):
                raise PatchError(f"invalid escape in pointer: {pointer!r}")
            i += 1
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _index(token: str, length: int, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return length
    if not (token.isascii() and token.isdigit()) or (len(token) > 1 and token[0] == "0"):
        raise PatchError(f"invalid array index: {token!r}")
    idx = int(token)
    if idx > length or (idx == length and not allow_end):
        raise PatchError(f"array index out of range: {token!r}")
    return idx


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
    if isinstance(a, (int, float)):
        return isinstance(b, (int, float)) and a == b
    return type(a) is type(b) and a == b


def _parent(doc: Any, tokens: List[str]) -> Any:
    cur = doc
    for tok in tokens[:-1]:
        if isinstance(cur, dict):
            if tok not in cur:
                raise PatchError(f"path not found at {tok!r}")
            cur = cur[tok]
        elif isinstance(cur, list):
            cur = cur[_index(tok, len(cur), False)]
        else:
            raise PatchError(f"cannot traverse scalar at {tok!r}")
    return cur


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise PatchError("operation must be an object")
    name = op.get("op")
    if not isinstance(name, str) or name not in _OPS:
        raise PatchError(f"unsupported operation: {name!r}")
    extra = set(op) - _ALLOWED_KEYS[name]
    if extra:
        raise PatchError(f"unknown members in {name}: {sorted(map(str, extra))}")
    if "path" not in op:
        raise PatchError(f"{name} requires 'path'")
    if name != "remove" and "value" not in op:
        raise PatchError(f"{name} requires 'value'")
    tokens = parse_pointer(op["path"])
    value = copy.deepcopy(op.get("value"))

    if not tokens:
        if name == "remove":
            raise PatchError("cannot remove the document root")
        if name == "test":
            if not _strict_equal(doc, value):
                raise PatchError("test failed at root")
            return doc
        return value

    parent = _parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if name == "add":
            parent[last] = value
            return doc
        if last not in parent:
            raise PatchError(f"path not found at {last!r}")
        if name == "remove":
            del parent[last]
        elif name == "replace":
            parent[last] = value
        elif not _strict_equal(parent[last], value):
            raise PatchError(f"test failed at {op['path']!r}")
    elif isinstance(parent, list):
        if name == "add":
            parent.insert(_index(last, len(parent), True), value)
            return doc
        idx = _index(last, len(parent), False)
        if name == "remove":
            del parent[idx]
        elif name == "replace":
            parent[idx] = value
        elif not _strict_equal(parent[idx], value):
            raise PatchError(f"test failed at {op['path']!r}")
    else:
        raise PatchError("cannot traverse scalar")
    return doc


def apply_patch(document: Any, operations: Sequence[Dict[str, Any]]) -> Any:
    """Return a new document with ``operations`` applied in order.

    The input is not modified.  Any failure raises :class:`PatchError`.
    """
    if isinstance(operations, (str, bytes, dict)) or not isinstance(operations, (list, tuple)):
        raise PatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for op in operations:
        result = _apply_one(result, op)
    return result
