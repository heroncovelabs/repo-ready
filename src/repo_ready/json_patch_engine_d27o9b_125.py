"""Apply RFC 6902 JSON Patch documents addressed by RFC 6901 JSON Pointers.

:func:`apply_patch` runs every operation (``add``, ``remove``, ``replace``,
``move``, ``copy`` and ``test``) against a deep copy of the input document and
returns the copy only when the whole patch succeeds.  If any operation fails,
the partially patched copy is discarded and a :class:`JsonPatchError` is
raised, so the patch is atomic and the caller's document is never mutated.

Pointers are validated strictly: they must be empty (the whole document) or
start with ``/``, and ``~`` may only appear as the escapes ``~0`` (``~``) and
``~1`` (``/``).  Array indices must be ``0`` or a decimal without leading
zeros; ``-`` (one past the last element) is accepted only as the target of an
``add``, ``move`` or ``copy``.  A ``move`` may not place a value inside
itself.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "JsonPatchTestError",
    "parse_pointer",
    "resolve_pointer",
    "apply_patch",
]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")
_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


class JsonPatchTestError(JsonPatchError):
    """Raised when a ``test`` operation finds a different value."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    if _BAD_ESCAPE_RE.search(pointer):
        raise JsonPointerError(f"invalid '~' escape in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``.

    The returned value is the live object from ``document``; nothing is
    modified.
    """
    return _walk(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return a patched deep copy of ``document``; the input is untouched."""
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {position}: {exc}") from exc
    return result


def _apply_operation(doc: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} operation is missing {member!r}")

    path = operation["path"]
    tokens = parse_pointer(path)
    if op == "add":
        return _add(doc, tokens, copy.deepcopy(operation["value"]), path)
    if op == "remove":
        _remove(doc, tokens, path)
        return doc
    if op == "replace":
        _walk(doc, tokens, path)
        if not tokens:
            return copy.deepcopy(operation["value"])
        _remove(doc, tokens, path)
        return _add(doc, tokens, copy.deepcopy(operation["value"]), path)
    if op == "test":
        actual = _walk(doc, tokens, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchTestError(f"test failed at {path!r}")
        return doc

    source = operation["from"]
    source_tokens = parse_pointer(source)
    value = _walk(doc, source_tokens, source)
    if op == "copy":
        return _add(doc, tokens, copy.deepcopy(value), path)
    if source_tokens == tokens:
        return doc
    if tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    _remove(doc, source_tokens, source)
    return _add(doc, tokens, value, path)


def _walk(doc: Any, tokens: list[str], pointer: str) -> Any:
    current = doc
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPointerError(f"member {token!r} not found for {pointer!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, pointer, allow_end=False)]
        else:
            raise JsonPointerError(f"cannot traverse into a scalar at {pointer!r}")
    return current


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def _parent(doc: Any, tokens: list[str], pointer: str) -> Any:
    parent = _walk(doc, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not an object or array")
    return parent


def _add(doc: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(doc, tokens, pointer)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_array_index(parent, tokens[-1], pointer, allow_end=True), value)
    return doc


def _remove(doc: Any, tokens: list[str], pointer: str) -> None:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(doc, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPointerError(f"member {tokens[-1]!r} not found for {pointer!r}")
        del parent[tokens[-1]]
    else:
        del parent[_array_index(parent, tokens[-1], pointer, allow_end=False)]


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
