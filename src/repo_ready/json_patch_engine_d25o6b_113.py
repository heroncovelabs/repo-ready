"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

``apply_patch`` never mutates its inputs: the document is deep-copied first and
all operations run on the copy, so any failure leaves the caller's document
untouched (atomic rollback).
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_ARRAY_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_LONE_TILDE_RE = re.compile(r"~(?![01])")
_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class JsonPatchError(Exception):
    """Raised when a JSON Patch document or one of its operations is invalid."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _LONE_TILDE_RE.search(raw):
            raise JsonPointerError(f"invalid escape sequence in pointer: {pointer!r}")
        # Order matters: '~1' must be decoded before '~0' so '~01' -> '~1'.
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, length: int) -> int:
    """Return an index of an existing array element, validating the token."""
    if not _ARRAY_INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index: {token!r}")
    index = int(token)
    if index >= length:
        raise JsonPointerError(f"array index {index} out of range (length {length})")
    return index


def _child(node: Any, token: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise JsonPointerError(f"key not found: {token!r}")
        return node[token]
    if isinstance(node, list):
        return node[_array_index(token, len(node))]
    raise JsonPointerError(f"cannot traverse into scalar value at {token!r}")


def _walk(document: Any, tokens: list[str]) -> Any:
    node = document
    for token in tokens:
        node = _child(node, token)
    return node


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` references inside ``document``."""
    return _walk(document, parse_pointer(pointer))


def _parent_and_key(document: Any, tokens: list[str]) -> tuple[Any, str]:
    if not tokens:
        raise JsonPointerError("the root document has no parent")
    parent = _walk(document, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError("parent of target is a scalar value")
    return parent, tokens[-1]


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _parent_and_key(document, tokens)
    if isinstance(parent, dict):
        parent[key] = value
    elif key == "-":
        parent.append(value)
    elif _ARRAY_INDEX_RE.fullmatch(key) and int(key) <= len(parent):
        parent.insert(int(key), value)
    else:
        raise JsonPointerError(f"invalid array insertion index: {key!r}")
    return document


def _remove(document: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the root document")
    parent, key = _parent_and_key(document, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key not found: {key!r}")
        del parent[key]
    else:
        del parent[_array_index(key, len(parent))]
    return document


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _parent_and_key(document, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key not found: {key!r}")
        parent[key] = value
    else:
        parent[_array_index(key, len(parent))] = value
    return document


def _json_equal(a: Any, b: Any) -> bool:
    """Equality that keeps JSON types apart (``true`` != ``1``)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return a == b


def _require_member(op: dict, name: str) -> Any:
    if name not in op:
        raise JsonPatchError(f"operation {op.get('op')!r} requires member {name!r}")
    return op[name]


def _require_path(op: dict, name: str) -> str:
    value = _require_member(op, name)
    if not isinstance(value, str):
        raise JsonPatchError(f"member {name!r} must be a string")
    return value


def _apply_operation(document: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("each operation must be an object")
    name = op.get("op")
    if name not in _OPERATIONS:
        raise JsonPatchError(f"unknown operation: {name!r}")
    path = _require_path(op, "path")

    if name in ("add", "replace", "test"):
        value = copy.deepcopy(_require_member(op, "value"))
    if name in ("move", "copy"):
        source = _require_path(op, "from")

    if name == "add":
        return _add(document, parse_pointer(path), value)
    if name == "remove":
        return _remove(document, parse_pointer(path))
    if name == "replace":
        return _replace(document, parse_pointer(path), value)
    if name == "move":
        source_tokens = parse_pointer(source)
        target_tokens = parse_pointer(path)
        if target_tokens[: len(source_tokens)] == source_tokens and len(target_tokens) > len(source_tokens):
            raise JsonPatchError("cannot move a location into one of its own descendants")
        moved = _walk(document, source_tokens) if source_tokens else document
        document = _remove(document, source_tokens)
        return _add(document, target_tokens, moved)
    if name == "copy":
        copied = copy.deepcopy(resolve_pointer(document, source))
        return _add(document, parse_pointer(path), copied)
    # test
    actual = resolve_pointer(document, path)
    if not _json_equal(actual, value):
        raise JsonPatchError(f"test operation failed at {path!r}")
    return document


def apply_patch(document: Any, patch: list) -> Any:
    """Apply an RFC 6902 ``patch`` to ``document`` and return the patched copy.

    The inputs are never mutated. If any operation fails, a ``JsonPatchError``
    (or subclass) is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            working = _apply_operation(working, op)
        except JsonPatchError as exc:
            raise type(exc)(f"patch operation {index}: {exc}") from exc
    return working
