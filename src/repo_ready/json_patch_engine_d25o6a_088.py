"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

The public entry point is :func:`apply_patch`. It never mutates the caller's
document or patch: all operations run on a deep copy, and the copy is only
returned when every operation succeeds. Any failure therefore rolls back the
whole patch atomically.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "PatchOperationError",
    "PatchTestFailed",
    "PointerError",
    "apply_patch",
    "json_equal",
    "parse_pointer",
    "unescape_token",
]

_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_BAD_TILDE_RE = re.compile(r"~(?![01])")
_SUPPORTED_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Base class for all JSON Patch / JSON Pointer errors."""


class PointerError(JsonPatchError):
    """A JSON Pointer is malformed or does not resolve in the document."""


class PatchOperationError(JsonPatchError):
    """An operation in a patch failed. ``index`` is its position in the patch."""

    def __init__(self, index: int, op: str, message: str) -> None:
        super().__init__(f"operation {index} ({op}): {message}")
        self.index = index
        self.op = op


class PatchTestFailed(PatchOperationError):
    """A ``test`` operation found a value that differs from the expected one."""


def unescape_token(token: str) -> str:
    """Decode one reference token: ``~1`` -> ``/`` then ``~0`` -> ``~``."""
    if _BAD_TILDE_RE.search(token):
        raise PointerError(f"invalid escape sequence in token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise PointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality where booleans never equal numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return type(a) is type(b) and a == b


def _parse_index(token: str, length: int, allow_end: bool) -> int:
    """Validate an array index token against a list of ``length`` items."""
    if not _INDEX_RE.match(token):
        raise PointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise PointerError(f"array index {index} out of range for length {length}")
    return index


def _get(doc: Any, tokens: list[str]) -> Any:
    node = doc
    for tok in tokens:
        if isinstance(node, dict):
            if tok not in node:
                raise PointerError(f"missing key {tok!r}")
            node = node[tok]
        elif isinstance(node, list):
            node = node[_parse_index(tok, len(node), allow_end=False)]
        else:
            raise PointerError(f"cannot traverse into scalar at {tok!r}")
    return node


def _resolve_parent(doc: Any, tokens: list[str]) -> tuple[Any, str]:
    parent = _get(doc, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise PointerError("parent of target is not a container")
    return parent, tokens[-1]


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _resolve_parent(doc, tokens)
    if isinstance(parent, dict):
        parent[key] = value
    elif key == "-":
        parent.append(value)
    else:
        parent.insert(_parse_index(key, len(parent), allow_end=True), value)
    return doc


def _remove(doc: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise PointerError("cannot remove the document root")
    parent, key = _resolve_parent(doc, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise PointerError(f"missing key {key!r}")
        del parent[key]
    else:
        del parent[_parse_index(key, len(parent), allow_end=False)]
    return doc


def _replace(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _resolve_parent(doc, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise PointerError(f"missing key {key!r}")
        parent[key] = value
    else:
        parent[_parse_index(key, len(parent), allow_end=False)] = value
    return doc


def _check_operation(index: int, operation: Any) -> tuple[str, dict[str, Any]]:
    if not isinstance(operation, dict):
        raise PatchOperationError(index, "?", "operation must be an object")
    op = operation.get("op")
    if op not in _SUPPORTED_OPS:
        raise PatchOperationError(index, str(op), f"unsupported op {op!r}")
    required = ["path"]
    if op in ("move", "copy"):
        required.append("from")
    if op in ("add", "replace", "test"):
        required.append("value")
    for field in required:
        if field not in operation:
            raise PatchOperationError(index, op, f"missing required member {field!r}")
    if not isinstance(operation["path"], str):
        raise PatchOperationError(index, op, "'path' must be a string")
    if "from" in operation and not isinstance(operation["from"], str):
        raise PatchOperationError(index, op, "'from' must be a string")
    return op, operation


def _apply_one(doc: Any, index: int, op: str, operation: dict[str, Any]) -> Any:
    path = parse_pointer(operation["path"])

    if op == "add":
        return _add(doc, path, copy.deepcopy(operation["value"]))
    if op == "replace":
        return _replace(doc, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(doc, path)
    if op == "test":
        actual = _get(doc, path)
        if not json_equal(actual, operation["value"]):
            raise PatchTestFailed(index, op, f"value at {operation['path']!r} differs")
        return doc

    source = parse_pointer(operation["from"])
    if op == "copy":
        value = copy.deepcopy(_get(doc, source))
        return _add(doc, path, value)

    # op == "move"
    if path[: len(source)] == source and len(path) > len(source):
        raise PointerError("cannot move a location into one of its own descendants")
    if path == source:
        _get(doc, source)  # existence check; moving onto itself is a no-op
        return doc
    value = _get(doc, source)
    doc = _remove(doc, source)
    return _add(doc, path, value)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the patched document.

    The input ``document`` and ``patch`` are never modified. If any operation
    fails, a :class:`PatchOperationError` (or subclass) is raised and no result
    is returned, so the caller never observes a partially applied patch.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")

    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        op, checked = _check_operation(index, operation)
        try:
            working = _apply_one(working, index, op, checked)
        except PatchOperationError:
            raise
        except JsonPatchError as exc:
            raise PatchOperationError(index, op, str(exc)) from exc
    return working
