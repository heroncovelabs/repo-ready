"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` applies a sequence of operations (``add``, ``remove``,
``replace``, ``move``, ``copy``, ``test``) to a deep copy of the document, so
the caller's input is never mutated.  The patch is atomic: if any operation
fails, a :class:`JsonPatchError` is raised and the partially patched copy is
discarded, leaving the original document exactly as it was.

``parse_pointer`` and ``resolve_pointer`` implement RFC 6901: pointers are
either the empty string (the whole document) or ``/``-separated reference
tokens in which ``~1`` stands for ``/`` and ``~0`` stands for ``~``.  Array
indices must be ``0`` or a decimal number without leading zeros; ``-`` (one
past the last element) is accepted only as the target of an ``add``.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

_INVALID_ESCAPE_RE = re.compile(r"~(?![01])")
_ARRAY_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_OPS_REQUIRING_VALUE = frozenset({"add", "replace", "test"})
_OPS_REQUIRING_FROM = frozenset({"move", "copy"})


class JsonPatchError(ValueError):
    """Raised when a pointer is malformed or a patch operation cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 ``pointer`` into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"JSON Pointer must start with '/': {pointer!r}")
    if _INVALID_ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"invalid '~' escape in JSON Pointer: {pointer!r}")
    # ``~1`` must be decoded before ``~0`` so that ``~01`` becomes ``~1``.
    return [
        token.replace("~1", "/").replace("~0", "~")
        for token in pointer[1:].split("/")
    ]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references inside ``document``."""
    return _resolve(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` atomically and return the patched copy of ``document``."""
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a sequence of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return result


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    path = operation.get("path")
    if not isinstance(path, str):
        raise JsonPatchError("operation is missing a string 'path'")
    if op in _OPS_REQUIRING_VALUE and "value" not in operation:
        raise JsonPatchError(f"'{op}' operation is missing 'value'")
    if op in _OPS_REQUIRING_FROM and not isinstance(operation.get("from"), str):
        raise JsonPatchError(f"'{op}' operation is missing a string 'from'")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        _resolve(document, tokens, path)
        if not tokens:
            return copy.deepcopy(operation["value"])
        _remove(document, tokens, path)
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "move":
        source = operation["from"]
        source_tokens = parse_pointer(source)
        if source_tokens == tokens:
            _resolve(document, tokens, path)
            return document
        if tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(
                f"cannot move {source!r} into its own descendant {path!r}"
            )
        value = _resolve(document, source_tokens, source)
        _remove(document, source_tokens, source)
        return _add(document, tokens, value, path)
    if op == "copy":
        source = operation["from"]
        value = copy.deepcopy(_resolve(document, parse_pointer(source), source))
        return _add(document, tokens, value, path)
    if op == "test":
        actual = _resolve(document, tokens, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    raise JsonPatchError(f"unknown operation {op!r}")


def _resolve(document: Any, tokens: list[str], pointer: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path not found: {pointer!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, pointer)]
        else:
            raise JsonPatchError(f"cannot traverse into scalar at {pointer!r}")
    return current


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = _resolve(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return parent


def _array_index(
    array: list[Any], token: str, pointer: str, *, allow_end: bool = False
) -> int:
    if token == "-" and allow_end:
        return len(array)
    if not _ARRAY_INDEX_RE.match(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> None:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"path not found: {pointer!r}")
        del parent[token]
    else:
        del parent[_array_index(parent, token, pointer)]


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, treating booleans and numbers as distinct types."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right
