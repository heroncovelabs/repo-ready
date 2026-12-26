"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

:func:`apply_patch` returns a new document and never mutates its inputs.
The patch runs on a deep copy of the document, so any failure leaves the
caller's document unchanged (atomic rollback).

Pointers are validated strictly: ``~`` may only be followed by ``0`` or
``1``, array indices must be canonical non-negative integers (no sign, no
leading zeros), and ``-`` is only valid as the end-of-array position of an
``add`` operation.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "get_pointer",
    "parse_pointer",
]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_TILDE_RE = re.compile(r"~(?![01])")


class JsonPatchError(Exception):
    """Raised when a patch document or one of its operations is invalid."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"JSON Pointer must start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_TILDE_RE.search(raw):
            raise JsonPointerError(f"invalid escape in JSON Pointer token {raw!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _index(token: str, length: int, allow_end: bool = False) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = length + 1 if allow_end else length
    if index >= limit:
        raise JsonPointerError(f"array index {index} out of range")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"missing member {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, len(container))]
    raise JsonPointerError(f"cannot descend into scalar at {token!r}")


def _lookup(document: Any, tokens: list[str]) -> Any:
    current = document
    for token in tokens:
        current = _child(current, token)
    return current


def get_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer``; raises :class:`JsonPointerError` if missing."""
    return _lookup(document, parse_pointer(pointer))


def _add(root: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _lookup(root, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_index(key, len(parent), allow_end=True), value)
    else:
        raise JsonPointerError(f"cannot add into scalar at {key!r}")
    return root


def _remove(root: Any, tokens: list[str]) -> tuple[Any, Any]:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _lookup(root, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"missing member {key!r}")
        return root, parent.pop(key)
    if isinstance(parent, list):
        return root, parent.pop(_index(key, len(parent)))
    raise JsonPointerError(f"cannot remove from scalar at {key!r}")


def _replace(root: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _lookup(root, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"missing member {key!r}")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_index(key, len(parent))] = value
    else:
        raise JsonPointerError(f"cannot replace inside scalar at {key!r}")
    return root


def _json_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _apply_op(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = op.get("op")
    if name not in OPERATIONS:
        raise JsonPatchError(f"unsupported operation {name!r}")
    if not isinstance(op.get("path"), str):
        raise JsonPatchError("operation 'path' must be a string")
    tokens = parse_pointer(op["path"])

    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError(f"operation {name!r} requires 'value'")
    if name in ("move", "copy"):
        if not isinstance(op.get("from"), str):
            raise JsonPatchError(f"operation {name!r} requires string 'from'")
        from_tokens = parse_pointer(op["from"])

    if name == "add":
        return _add(doc, tokens, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(doc, tokens)[0]
    if name == "replace":
        return _replace(doc, tokens, copy.deepcopy(op["value"]))
    if name == "move":
        if len(tokens) > len(from_tokens) and tokens[: len(from_tokens)] == from_tokens:
            raise JsonPatchError("cannot move a location into its own descendant")
        doc, value = _remove(doc, from_tokens)
        return _add(doc, tokens, value)
    if name == "copy":
        return _add(doc, tokens, copy.deepcopy(_lookup(doc, from_tokens)))
    # test
    if not _json_equal(_lookup(doc, tokens), op["value"]):
        raise JsonPatchError(f"test failed at {op['path']!r}")
    return doc


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 ``patch`` to ``document`` and return the result.

    The inputs are never mutated. If any operation fails, the exception
    propagates and no partial result is returned. The raised exception keeps
    its type (:class:`JsonPatchError` or :class:`JsonPointerError`) and its
    message names the failing operation index.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            working = _apply_op(working, op)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return working
