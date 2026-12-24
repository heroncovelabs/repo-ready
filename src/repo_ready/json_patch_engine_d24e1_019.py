"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers."""

from __future__ import annotations

import copy
from typing import Any, Iterable, List, Mapping

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "JsonPatchTestFailed",
    "parse_pointer",
    "escape_token",
    "resolve",
    "apply_patch",
]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a patch cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed or unresolvable JSON Pointers."""


class JsonPatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match."""


def escape_token(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def parse_pointer(pointer: str) -> List[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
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


def _parent(doc: Any, tokens: List[str]) -> Any:
    cur = doc
    for tok in tokens[:-1]:
        if isinstance(cur, dict):
            if tok not in cur:
                raise JsonPointerError(f"missing path segment: {tok!r}")
            cur = cur[tok]
        elif isinstance(cur, list):
            cur = cur[_index(tok, len(cur), False)]
        else:
            raise JsonPointerError(f"cannot traverse scalar at {tok!r}")
    return cur


def resolve(doc: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` (not a copy)."""
    tokens = parse_pointer(pointer)
    if not tokens:
        return doc
    parent = _parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"missing key: {last!r}")
        return parent[last]
    if isinstance(parent, list):
        return parent[_index(last, len(parent), False)]
    raise JsonPointerError(f"cannot traverse scalar at {last!r}")


def _add(doc: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_index(last, len(parent), True), value)
    else:
        raise JsonPointerError(f"cannot add into scalar at {last!r}")
    return doc


def _remove(doc: Any, tokens: List[str]) -> Any:
    if not tokens:
        raise JsonPointerError("cannot remove the document root")
    parent = _parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"missing key: {last!r}")
        return parent.pop(last)
    if isinstance(parent, list):
        return parent.pop(_index(last, len(parent), False))
    raise JsonPointerError(f"cannot remove from scalar at {last!r}")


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


def _apply_one(doc: Any, op: Mapping[str, Any]) -> Any:
    if not isinstance(op, Mapping):
        raise JsonPatchError("operation must be an object")
    name = op.get("op")
    if name not in OPERATIONS:
        raise JsonPatchError(f"unknown operation: {name!r}")
    if "path" not in op:
        raise JsonPatchError("operation missing 'path'")
    tokens = parse_pointer(op["path"])

    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError(f"'{name}' requires 'value'")
    if name in ("move", "copy") and "from" not in op:
        raise JsonPatchError(f"'{name}' requires 'from'")

    if name == "add":
        return _add(doc, tokens, copy.deepcopy(op["value"]))
    if name == "remove":
        _remove(doc, tokens)
        return doc
    if name == "replace":
        if not tokens:
            return copy.deepcopy(op["value"])
        resolve(doc, op["path"])  # must exist
        _remove(doc, tokens)
        return _add(doc, tokens, copy.deepcopy(op["value"]))
    if name == "test":
        if not _equal(resolve(doc, op["path"]), op["value"]):
            raise JsonPatchTestFailed(f"test failed at {op['path']!r}")
        return doc

    src = parse_pointer(op["from"])
    if name == "copy":
        return _add(doc, tokens, copy.deepcopy(resolve(doc, op["from"])))
    # move
    if not src:
        if tokens:
            raise JsonPatchError("cannot move a location into its own descendant")
        return doc
    if tokens[: len(src)] == src and len(tokens) > len(src):
        raise JsonPatchError("cannot move a location into its own descendant")
    if tokens == src:
        resolve(doc, op["from"])
        return doc
    value = _remove(doc, src)
    return _add(doc, tokens, value)


def apply_patch(document: Any, patch: Iterable[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a deep copy of ``document`` atomically.

    The input is never mutated; on any failure the exception propagates and
    the caller's document is unchanged.
    """
    if isinstance(patch, (str, bytes, Mapping)):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for op in patch:
        result = _apply_one(result, op)
    return result
