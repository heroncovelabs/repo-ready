"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers."""

from __future__ import annotations

import copy
from typing import Any

__all__ = ["JsonPatchError", "parse_pointer", "resolve_pointer", "apply_patch"]


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or fails."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"invalid JSON Pointer: {pointer!r}")
    out = []
    for tok in pointer[1:].split("/"):
        i = tok.find("~")
        while i != -1:
            if tok[i + 1 : i + 2] not in ("0", "1"):
                raise JsonPatchError(f"invalid escape in pointer: {pointer!r}")
            i = tok.find("~", i + 2)
        out.append(tok.replace("~1", "/").replace("~0", "~"))
    return out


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
                raise JsonPatchError(f"missing key: {tok!r}")
            cur = cur[tok]
        elif isinstance(cur, list):
            cur = cur[_index(tok, len(cur), False)]
        else:
            raise JsonPatchError(f"cannot traverse into scalar at {tok!r}")
    return cur


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return a deep copy of the value at ``pointer`` without touching ``doc``."""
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
            raise JsonPatchError(f"missing key: {last!r}")
        return doc, parent.pop(last)
    if isinstance(parent, list):
        return doc, parent.pop(_index(last, len(parent), False))
    raise JsonPatchError("parent is not a container")


def _apply_op(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = op.get("op")
    if name not in ("add", "remove", "replace", "move", "copy", "test"):
        raise JsonPatchError(f"unknown op: {name!r}")
    if "path" not in op:
        raise JsonPatchError("missing 'path'")
    path = parse_pointer(op["path"])
    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError("missing 'value'")
    if name in ("move", "copy") and "from" not in op:
        raise JsonPatchError("missing 'from'")

    if name == "add":
        return _add(doc, path, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(doc, path)[0]
    if name == "replace":
        _walk(doc, path)  # target must exist
        if path:
            doc, _ = _remove(doc, path)
        return _add(doc, path, copy.deepcopy(op["value"]))
    if name == "test":
        if _walk(doc, path) != op["value"]:
            raise JsonPatchError(f"test failed at {op['path']!r}")
        return doc
    src = parse_pointer(op["from"])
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


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document``; the input is never mutated.

    Any failure raises :class:`JsonPatchError` and yields no partial result.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    doc = copy.deepcopy(document)
    for n, op in enumerate(patch):
        try:
            doc = _apply_op(doc, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {n} failed: {exc}") from exc
    return doc
