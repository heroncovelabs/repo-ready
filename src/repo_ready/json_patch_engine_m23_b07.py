"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

The caller's document is never mutated: ``apply_patch`` works on a deep copy and
only returns it when every operation succeeded, so any failure leaves nothing
partially applied (atomic rollback).
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_INDEX_RE = re.compile(r"(0|[1-9][0-9]*)")
_INVALID_ESCAPE_RE = re.compile(r"~(?![01])")
_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a JSON Pointer or JSON Patch operation is invalid or fails."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    ``""`` denotes the whole document. Otherwise the pointer must start with
    ``/``; ``~1`` unescapes to ``/`` and ``~0`` to ``~`` (in that order).
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"invalid JSON Pointer (must start with '/'): {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _INVALID_ESCAPE_RE.search(raw):
            raise JsonPatchError(f"invalid escape sequence in JSON Pointer: {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` references inside ``document``."""
    return _resolve_tokens(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input ``document`` and ``patch`` are left untouched. Raises
    ``JsonPatchError`` if any operation fails; no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    doc = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            doc = _apply_op(doc, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return doc


def _apply_op(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = op.get("op")
    if name not in _OPS:
        raise JsonPatchError(f"unsupported operation: {name!r}")
    if "path" not in op:
        raise JsonPatchError(f"'{name}' requires 'path'")
    path = op["path"]
    tokens = parse_pointer(path)

    if name in ("add", "replace", "test"):
        if "value" not in op:
            raise JsonPatchError(f"'{name}' requires 'value'")
        value = copy.deepcopy(op["value"])
        if name == "add":
            return _add(doc, tokens, value, path)
        if name == "replace":
            return _replace(doc, tokens, value, path)
        if not _json_equal(_resolve_tokens(doc, tokens, path), value):
            raise JsonPatchError(f"test failed at {path!r}")
        return doc

    if name == "remove":
        _remove(doc, tokens, path)
        return doc

    # move / copy
    if "from" not in op:
        raise JsonPatchError(f"'{name}' requires 'from'")
    source = op["from"]
    source_tokens = parse_pointer(source)
    if name == "copy":
        value = copy.deepcopy(_resolve_tokens(doc, source_tokens, source))
        return _add(doc, tokens, value, path)

    if len(tokens) > len(source_tokens) and tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value = _remove(doc, source_tokens, source)
    return _add(doc, tokens, value, path)


def _resolve_tokens(doc: Any, tokens: list[str], pointer: str) -> Any:
    cur = doc
    for token in tokens:
        cur = _get_child(cur, token, pointer)
    return cur


def _get_child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"path not found: {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_list_index(token, pointer, len(container), allow_end=False)]
    raise JsonPatchError(f"cannot traverse a scalar value at {pointer!r}")


def _list_index(token: str, pointer: str, length: int, allow_end: bool) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _add(doc: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _resolve_tokens(doc, tokens[:-1], pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_list_index(key, pointer, len(parent), allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add into a scalar value at {pointer!r}")
    return doc


def _remove(doc: Any, tokens: list[str], pointer: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _resolve_tokens(doc, tokens[:-1], pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path not found: {pointer!r}")
        return parent.pop(key)
    if isinstance(parent, list):
        return parent.pop(_list_index(key, pointer, len(parent), allow_end=False))
    raise JsonPatchError(f"cannot remove from a scalar value at {pointer!r}")


def _replace(doc: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _resolve_tokens(doc, tokens[:-1], pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path not found: {pointer!r}")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_list_index(key, pointer, len(parent), allow_end=False)] = value
    else:
        raise JsonPatchError(f"cannot replace inside a scalar value at {pointer!r}")
    return doc


def _json_equal(a: Any, b: Any) -> bool:
    """Equality with JSON semantics: booleans never equal numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return a == b
