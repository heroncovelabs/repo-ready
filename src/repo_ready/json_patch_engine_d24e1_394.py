"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a sequence of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  Application is atomic: the operations run against a deep
copy, so if any operation fails a :class:`JsonPatchError` is raised and the
caller's document (and patch) are left exactly as they were.

:func:`parse_pointer` splits a JSON Pointer into unescaped reference tokens
(``~1`` becomes ``/`` and ``~0`` becomes ``~``) and :func:`resolve_pointer`
looks a pointer up in a document without modifying it.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

_APPEND_TOKEN = "-"
_VALUE_OPS = frozenset({"add", "replace", "test"})
_FROM_OPS = frozenset({"move", "copy"})
_OPS = _VALUE_OPS | _FROM_OPS | {"remove"}


class JsonPointerError(ValueError):
    """Raised for malformed JSON Pointers or references that do not resolve."""


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or one of its operations fails."""


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of ``pointer``.

    The empty string refers to the whole document and yields no tokens.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    return [_unescape(token, pointer) for token in pointer[1:].split("/")]


def _unescape(token: str, pointer: str) -> str:
    position = token.find("~")
    while position != -1:
        if token[position + 1 : position + 2] not in ("0", "1"):
            raise JsonPointerError(f"invalid escape sequence in pointer {pointer!r}")
        position = token.find("~", position + 2)
    # Order matters: "~01" must become "~1", not "/".
    return token.replace("~1", "/").replace("~0", "~")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    return _resolve(document, parse_pointer(pointer), pointer)


def _resolve(document: Any, tokens: Sequence[str], pointer: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPointerError(f"member {token!r} not found for pointer {pointer!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, pointer, allow_end=False)]
        else:
            raise JsonPointerError(f"cannot traverse into a scalar for pointer {pointer!r}")
    return current


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    """Validate ``token`` as an index into ``array``.

    ``allow_end`` permits ``-`` and ``len(array)``, which only ``add`` may use.
    """
    if token == _APPEND_TOKEN:
        if allow_end:
            return len(array)
        raise JsonPointerError(f"'-' is not a valid existing index in pointer {pointer!r}")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to ``document`` and return the patched copy.

    Neither argument is mutated.  Any failure raises :class:`JsonPatchError`
    and discards every operation applied so far.
    """
    if isinstance(patch, (str, bytes, Mapping)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a sequence of operation objects")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except (JsonPointerError, JsonPatchError) as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return result


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _OPS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _require(operation, "path")
    tokens = parse_pointer(path)
    if op in _VALUE_OPS:
        value = copy.deepcopy(_require(operation, "value"))
    if op in _FROM_OPS:
        from_path = _require(operation, "from")
        from_tokens = parse_pointer(from_path)

    if op == "add":
        return _add(document, tokens, value, path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        if not tokens:
            return value
        _remove(document, tokens, path)
        return _add(document, tokens, value, path)
    if op == "test":
        if not _json_equal(_resolve(document, tokens, path), value):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    if op == "copy":
        moved = copy.deepcopy(_resolve(document, from_tokens, from_path))
        return _add(document, tokens, moved, path)
    # move
    if from_tokens == tokens:
        _resolve(document, from_tokens, from_path)
        return document
    if tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"cannot move {from_path!r} into its own descendant {path!r}")
    moved = _remove(document, from_tokens, from_path)
    return _add(document, tokens, moved, path)


def _require(operation: Mapping[str, Any], member: str) -> Any:
    if member not in operation:
        raise JsonPatchError(f"op {operation['op']!r} requires {member!r}")
    value = operation[member]
    if member in ("path", "from") and not isinstance(value, str):
        raise JsonPatchError(f"{member!r} must be a string")
    return value


def _add(document: Any, tokens: list[str], value: Any, path: str) -> Any:
    if not tokens:
        return value
    parent = _resolve(document, tokens[:-1], path)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, key, path, allow_end=True), value)
    else:
        raise JsonPatchError(f"parent of {path!r} is not a container")
    return document


def _remove(document: Any, tokens: list[str], path: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _resolve(document, tokens[:-1], path)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} not found at {path!r}")
        return parent.pop(key)
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, key, path, allow_end=False))
    raise JsonPatchError(f"parent of {path!r} is not a container")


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
