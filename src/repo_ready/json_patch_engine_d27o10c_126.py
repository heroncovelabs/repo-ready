"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

``apply_patch`` works on a deep copy of the document, so the caller's input is
never mutated and any failure leaves the caller's data untouched (atomic
rollback).
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "parse_pointer",
    "resolve_pointer",
    "apply_patch",
]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_TILDE = re.compile(r"~(?![01])")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(Exception):
    """Raised for invalid pointers, invalid patches and failed operations."""


def _unescape(token: str) -> str:
    if _BAD_TILDE.search(token):
        raise JsonPatchError(f"invalid escape sequence in pointer token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"JSON Pointer must be empty or start with '/': {pointer!r}")
    return [_unescape(token) for token in pointer[1:].split("/")]


def _index(token: str, seq: list[Any], allow_end: bool) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    idx = int(token)
    limit = len(seq) if allow_end else len(seq) - 1
    if idx > limit:
        raise JsonPatchError(f"array index {idx} out of range")
    return idx


def _walk(doc: Any, tokens: list[str]) -> Any:
    node = doc
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchError(f"missing member {token!r}")
            node = node[token]
        elif isinstance(node, list):
            node = node[_index(token, node, allow_end=False)]
        else:
            raise JsonPatchError(f"cannot traverse into scalar at {token!r}")
    return node


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value referenced by ``pointer`` without copying it."""
    return _walk(doc, parse_pointer(pointer))


def _split_parent(doc: Any, tokens: list[str]) -> tuple[Any, str]:
    parent = _walk(doc, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError("parent of target is not a container")
    return parent, tokens[-1]


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, last = _split_parent(doc, tokens)
    if isinstance(parent, dict):
        parent[last] = value
    elif last == "-":
        parent.append(value)
    else:
        parent.insert(_index(last, parent, allow_end=True), value)
    return doc


def _remove(doc: Any, tokens: list[str]) -> tuple[Any, Any]:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent, last = _split_parent(doc, tokens)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"missing member {last!r}")
        return doc, parent.pop(last)
    return doc, parent.pop(_index(last, parent, allow_end=False))


def _replace(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, last = _split_parent(doc, tokens)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"missing member {last!r}")
        parent[last] = value
    else:
        parent[_index(last, parent, allow_end=False)] = value
    return doc


def _json_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return a == b


def _require(op: dict[str, Any], member: str) -> Any:
    if member not in op:
        raise JsonPatchError(f"operation {op.get('op')!r} requires member {member!r}")
    return op[member]


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("each patch operation must be an object")
    name = op.get("op")
    if name not in _OPERATIONS:
        raise JsonPatchError(f"unsupported operation {name!r}")
    tokens = parse_pointer(_require(op, "path"))

    if name == "add":
        return _add(doc, tokens, copy.deepcopy(_require(op, "value")))
    if name == "replace":
        return _replace(doc, tokens, copy.deepcopy(_require(op, "value")))
    if name == "remove":
        return _remove(doc, tokens)[0]
    if name == "test":
        actual = _walk(doc, tokens)
        expected = _require(op, "value")
        if not _json_equal(actual, expected):
            raise JsonPatchError(f"test failed at {op['path']!r}")
        return doc

    source = parse_pointer(_require(op, "from"))
    if name == "copy":
        value = copy.deepcopy(_walk(doc, source))
        return _add(doc, tokens, value)

    # move
    if len(tokens) > len(source) and tokens[: len(source)] == source:
        raise JsonPatchError("cannot move a location into its own descendant")
    doc, value = _remove(doc, source)
    return _add(doc, tokens, value)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input is never mutated. If any operation fails, a JsonPatchError is
    raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for op in patch:
        result = _apply_one(result, op)
    return result
