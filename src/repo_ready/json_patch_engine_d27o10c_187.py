"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers."""

from __future__ import annotations

import copy
from typing import Any


class JsonPatchError(Exception):
    """Raised when a patch or pointer is invalid or an operation fails."""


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
        i = 0
        while True:
            i = raw.find("~", i)
            if i < 0:
                break
            if raw[i + 1 : i + 2] not in ("0", "1"):
                raise JsonPatchError(f"invalid escape in pointer: {pointer!r}")
            i += 2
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


def _resolve_parent(doc: Any, tokens: list[str]) -> Any:
    cur = doc
    for tok in tokens[:-1]:
        if isinstance(cur, dict):
            if tok not in cur:
                raise JsonPatchError(f"missing path segment: {tok!r}")
            cur = cur[tok]
        elif isinstance(cur, list):
            cur = cur[_index(tok, len(cur), False)]
        else:
            raise JsonPatchError(f"cannot traverse into scalar at {tok!r}")
    return cur


def _get(doc: Any, pointer: str) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return doc
    parent = _resolve_parent(doc, tokens)
    tok = tokens[-1]
    if isinstance(parent, dict):
        if tok not in parent:
            raise JsonPatchError(f"missing path: {pointer!r}")
        return parent[tok]
    if isinstance(parent, list):
        return parent[_index(tok, len(parent), False)]
    raise JsonPatchError(f"cannot traverse into scalar at {pointer!r}")


def _add(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = _resolve_parent(doc, tokens)
    tok = tokens[-1]
    if isinstance(parent, dict):
        parent[tok] = value
    elif isinstance(parent, list):
        parent.insert(_index(tok, len(parent), True), value)
    else:
        raise JsonPatchError(f"cannot add into scalar at {pointer!r}")
    return doc


def _remove(doc: Any, pointer: str) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _resolve_parent(doc, tokens)
    tok = tokens[-1]
    if isinstance(parent, dict):
        if tok not in parent:
            raise JsonPatchError(f"missing path: {pointer!r}")
        del parent[tok]
    elif isinstance(parent, list):
        del parent[_index(tok, len(parent), False)]
    else:
        raise JsonPatchError(f"cannot remove from scalar at {pointer!r}")
    return doc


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


def _apply_op(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = op.get("op")
    if "path" not in op:
        raise JsonPatchError("operation missing 'path'")
    path = op["path"]
    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError(f"operation {name!r} missing 'value'")
    if name in ("move", "copy") and "from" not in op:
        raise JsonPatchError(f"operation {name!r} missing 'from'")

    if name == "add":
        return _add(doc, path, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(doc, path)
    if name == "replace":
        _get(doc, path)
        if not parse_pointer(path):
            return copy.deepcopy(op["value"])
        doc = _remove(doc, path)
        return _add(doc, path, copy.deepcopy(op["value"]))
    if name == "test":
        if not _equal(_get(doc, path), op["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return doc
    if name in ("move", "copy"):
        src = op["from"]
        src_tokens = parse_pointer(src)
        dst_tokens = parse_pointer(path)
        value = copy.deepcopy(_get(doc, src))
        if name == "copy":
            return _add(doc, path, value)
        if src_tokens == dst_tokens:
            return doc
        if dst_tokens[: len(src_tokens)] == src_tokens:
            raise JsonPatchError("cannot move a location into its own descendant")
        doc = _remove(doc, src)
        return _add(doc, path, value)
    raise JsonPatchError(f"unknown operation: {name!r}")


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document``; the input is never mutated.

    Any failure raises JsonPatchError and leaves no partial result.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    doc = copy.deepcopy(document)
    for op in patch:
        doc = _apply_op(doc, op)
    return doc
