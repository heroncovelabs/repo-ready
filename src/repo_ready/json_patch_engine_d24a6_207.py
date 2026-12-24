"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Sequence

__all__ = ["JsonPatchError", "parse_pointer", "resolve", "apply_patch"]


class JsonPatchError(ValueError):
    """Raised for invalid pointers, invalid operations or failed tests."""


def parse_pointer(pointer: str) -> List[str]:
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
            if raw[i + 1:i + 2] not in ("0", "1"):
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


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"missing key: {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, len(container), False)]
    raise JsonPatchError(f"cannot traverse into scalar at {token!r}")


def _walk(doc: Any, tokens: Sequence[str]) -> Any:
    for t in tokens:
        doc = _child(doc, t)
    return doc


def resolve(document: Any, pointer: str) -> Any:
    """Return a deep copy of the value at ``pointer``."""
    return copy.deepcopy(_walk(document, parse_pointer(pointer)))


def _add(doc: Any, tokens: List[str], value: Any) -> Any:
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


def _remove(doc: Any, tokens: List[str]) -> Any:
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
    return a == b


def _need(op: Dict[str, Any], key: str) -> Any:
    if key not in op:
        raise JsonPatchError(f"operation missing {key!r}: {op!r}")
    return op[key]


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = _need(op, "op")
    tokens = parse_pointer(_need(op, "path"))
    if name == "add":
        return _add(doc, tokens, copy.deepcopy(_need(op, "value")))
    if name == "remove":
        _remove(doc, tokens)
        return doc
    if name == "replace":
        value = copy.deepcopy(_need(op, "value"))
        _walk(doc, tokens)  # target must exist
        if not tokens:
            return value
        _remove(doc, tokens)
        return _add(doc, tokens, value)
    if name in ("move", "copy"):
        src = parse_pointer(_need(op, "from"))
        if name == "copy":
            return _add(doc, tokens, copy.deepcopy(_walk(doc, src)))
        if tokens[:len(src)] == src and len(tokens) > len(src):
            raise JsonPatchError("cannot move a location into its own descendant")
        if src == tokens:
            _walk(doc, src)
            return doc
        value = _remove(doc, src)
        return _add(doc, tokens, value)
    if name == "test":
        if not _equal(_walk(doc, tokens), _need(op, "value")):
            raise JsonPatchError(f"test failed at {op['path']!r}")
        return doc
    raise JsonPatchError(f"unknown operation: {name!r}")


def apply_patch(document: Any, patch: Sequence[Dict[str, Any]]) -> Any:
    """Apply ``patch`` atomically; the input document is never mutated.

    Returns the new document. On any failure JsonPatchError is raised and
    the caller's document is untouched.
    """
    if isinstance(patch, (str, bytes, dict)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a list of operations")
    work = copy.deepcopy(document)
    for op in patch:
        try:
            work = _apply_one(work, op)
        except JsonPatchError:
            raise
        except (TypeError, IndexError, KeyError, ValueError) as exc:
            raise JsonPatchError(str(exc)) from exc
    return work
