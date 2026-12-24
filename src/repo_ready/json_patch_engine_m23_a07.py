"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

``apply_patch`` never mutates its inputs: it works on a deep copy of the
document and returns the patched copy, so any failure leaves the caller's
document untouched (atomic rollback). ``parse_pointer`` validates and unescapes
pointers (``~1`` -> ``/`` then ``~0`` -> ``~``); ``resolve_pointer`` traverses
dicts and lists with it.

Every error is raised as :class:`JsonPatchError`, a ``ValueError`` subclass.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "parse_pointer", "resolve_pointer", "apply_patch"]

_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")
_OPS_WITH_VALUE = ("add", "replace", "test")
_OPS_WITH_FROM = ("move", "copy")


class JsonPatchError(ValueError):
    """Raised for any invalid pointer, patch document, or failed operation."""


def parse_pointer(pointer: str) -> list[str]:
    """Split and unescape an RFC 6901 pointer into reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"JSON Pointer must start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw):
            raise JsonPatchError(f"invalid escape sequence in JSON Pointer: {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _list_index(items: list, token: str, allow_end: bool) -> int:
    """Validate ``token`` as an array index into ``items``.

    ``allow_end`` permits ``-`` (one past the end) and the index ``len(items)``.
    """
    if allow_end and token == "-":
        return len(items)
    if not _INDEX_RE.match(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(items) if allow_end else len(items) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _walk(document: Any, tokens: list[str]) -> Any:
    """Return the value at ``tokens``; every step must exist."""
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path not found: missing key {token!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_list_index(current, token, allow_end=False)]
        else:
            raise JsonPatchError(f"cannot traverse into scalar at {token!r}")
    return current


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` designates inside ``document``."""
    return _walk(document, parse_pointer(pointer))


def _parent_and_key(document: Any, pointer: str) -> tuple[Any, str]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("operation requires a non-root path")
    parent = _walk(document, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return parent, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    if not parse_pointer(pointer):
        return value
    parent, key = _parent_and_key(document, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    else:
        parent.insert(_list_index(parent, key, allow_end=True), value)
    return document


def _remove(document: Any, pointer: str) -> tuple[Any, Any]:
    if not parse_pointer(pointer):
        raise JsonPatchError("cannot remove the document root")
    parent, key = _parent_and_key(document, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path not found: missing key {key!r}")
        return document, parent.pop(key)
    return document, parent.pop(_list_index(parent, key, allow_end=False))


def _replace(document: Any, pointer: str, value: Any) -> Any:
    if not parse_pointer(pointer):
        return value
    parent, key = _parent_and_key(document, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path not found: missing key {key!r}")
        parent[key] = value
    else:
        parent[_list_index(parent, key, allow_end=False)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Equality with JSON semantics: booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[k], right[k]) for k in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right


def _apply_operation(document: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = op.get("op")
    path = op.get("path")
    if not isinstance(path, str):
        raise JsonPatchError("operation 'path' must be a string")
    if name in _OPS_WITH_VALUE and "value" not in op:
        raise JsonPatchError(f"operation {name!r} requires 'value'")
    if name in _OPS_WITH_FROM and not isinstance(op.get("from"), str):
        raise JsonPatchError(f"operation {name!r} requires a string 'from'")

    if name == "add":
        return _add(document, path, copy.deepcopy(op["value"]))
    if name == "remove":
        document, _ = _remove(document, path)
        return document
    if name == "replace":
        return _replace(document, path, copy.deepcopy(op["value"]))
    if name == "move":
        source = op["from"]
        source_tokens = parse_pointer(source)
        path_tokens = parse_pointer(path)
        if len(path_tokens) > len(source_tokens) and path_tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError("cannot move a location into one of its own descendants")
        document, value = _remove(document, source)
        return _add(document, path, value)
    if name == "copy":
        value = copy.deepcopy(_walk(document, parse_pointer(op["from"])))
        return _add(document, path, value)
    if name == "test":
        actual = _walk(document, parse_pointer(path))
        if not _json_equal(actual, op["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    raise JsonPatchError(f"unknown operation {name!r}")


def apply_patch(document: Any, patch: list) -> Any:
    """Apply an RFC 6902 patch to a copy of ``document`` and return the result.

    The input document and patch are never mutated. If any operation fails,
    a :class:`JsonPatchError` is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            result = _apply_operation(result, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return result
