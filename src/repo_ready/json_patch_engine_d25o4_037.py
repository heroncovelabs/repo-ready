"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers."""

from __future__ import annotations

import copy
from typing import Any


class JsonPatchError(Exception):
    """Raised when a patch or pointer is invalid or cannot be applied."""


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


def _parent(doc: Any, tokens: list[str]) -> Any:
    cur = doc
    for tok in tokens[:-1]:
        if isinstance(cur, dict):
            if tok not in cur:
                raise JsonPatchError(f"missing path segment: {tok!r}")
            cur = cur[tok]
        elif isinstance(cur, list):
            cur = cur[_index(tok, len(cur), False)]
        else:
            raise JsonPatchError(f"cannot traverse scalar at {tok!r}")
    return cur


def _get(doc: Any, tokens: list[str]) -> Any:
    if not tokens:
        return doc
    parent = _parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"missing key: {last!r}")
        return parent[last]
    if isinstance(parent, list):
        return parent[_index(last, len(parent), False)]
    raise JsonPatchError(f"cannot traverse scalar at {last!r}")


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return a deep copy of the value at ``pointer``."""
    return copy.deepcopy(_get(doc, parse_pointer(pointer)))


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_index(last, len(parent), True), value)
    else:
        raise JsonPatchError(f"cannot add into scalar at {last!r}")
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
    if isinstance(parent, list):
        return doc, parent.pop(_index(last, len(parent), False))
    raise JsonPatchError(f"cannot remove from scalar at {last!r}")


def _require(op: dict, key: str) -> Any:
    if key not in op:
        raise JsonPatchError(f"operation missing {key!r}: {op!r}")
    return op[key]


def _equal(a: Any, b: Any) -> bool:
    """JSON equality: bools are not numbers, containers compared deeply."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return a == b


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = _require(op, "op")
    tokens = parse_pointer(_require(op, "path"))
    if name == "add":
        return _add(doc, tokens, copy.deepcopy(_require(op, "value")))
    if name == "remove":
        return _remove(doc, tokens)[0]
    if name == "replace":
        value = copy.deepcopy(_require(op, "value"))
        _get(doc, tokens)
        if not tokens:
            return value
        doc, _ = _remove(doc, tokens)
        return _add(doc, tokens, value)
    if name in ("move", "copy"):
        src = parse_pointer(_require(op, "from"))
        if name == "move":
            if src == tokens:
                _get(doc, src)
                return doc
            if tokens[: len(src)] == src:
                raise JsonPatchError("cannot move a location into its own descendant")
            doc, value = _remove(doc, src)
        else:
            value = copy.deepcopy(_get(doc, src))
        return _add(doc, tokens, value)
    if name == "test":
        if not _equal(_get(doc, tokens), _require(op, "value")):
            raise JsonPatchError(f"test failed at {op['path']!r}")
        return doc
    raise JsonPatchError(f"unknown operation: {name!r}")


def apply_patch(document: Any, patch: list) -> Any:
    """Apply ``patch`` to a copy of ``document``; the input is never mutated.

    Any failure raises :class:`JsonPatchError` and leaves nothing applied.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list")
    doc = copy.deepcopy(document)
    for op in patch:
        doc = _apply_one(doc, op)
    return doc
