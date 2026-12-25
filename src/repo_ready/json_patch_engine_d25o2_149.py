"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The caller's document is never mutated: the patch is
applied to a deep copy, and if any operation fails a :class:`JsonPatchError`
is raised and the partially patched copy is discarded, so a patch is applied
either completely or not at all.

JSON Pointers are validated strictly.  A non-empty pointer must start with
``/``, ``~`` may only appear as the escapes ``~0`` (``~``) and ``~1``
(``/``), and array indices must be ``0`` or a decimal number without leading
zeros.  The ``-`` index (one past the last element) is only accepted as the
target of an ``add``.  Parents of a target must already exist, and a value
cannot be moved into one of its own descendants.

The ``test`` operation compares values with JSON semantics, so ``true`` does
not equal ``1`` and ``1`` equals ``1.0``.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch is invalid or cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE_RE.search(token):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    # ~1 must be decoded before ~0 so that "~01" becomes "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def _array_index(array: list, token: str, *, allow_end: bool) -> int:
    """Convert ``token`` to an index into ``array``.

    With ``allow_end`` the index may equal ``len(array)`` (``-`` maps there),
    which is only meaningful as an insertion point.
    """
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError("index '-' refers to a nonexistent array element")
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} is out of range")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into a scalar with token {token!r}")


def _walk(document: Any, tokens: list[str]) -> Any:
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to in ``document``."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, token, allow_end=True), value)
    else:
        raise JsonPatchError("parent of the target is not an object or array")
    return document


def _remove(document: Any, tokens: list[str]) -> tuple[Any, Any]:
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} does not exist")
        return document, parent.pop(token)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(parent, token, allow_end=False))
    raise JsonPatchError("parent of the target is not an object or array")


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} does not exist")
        parent[token] = value
    elif isinstance(parent, list):
        parent[_array_index(parent, token, allow_end=False)] = value
    else:
        raise JsonPatchError("parent of the target is not an object or array")
    return document


def _require(operation: dict, member: str) -> Any:
    if member not in operation:
        raise JsonPatchError(f"operation {operation.get('op')!r} requires {member!r}")
    return operation[member]


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("each operation must be an object")
    op = _require(operation, "op")
    path = parse_pointer(_require(operation, "path"))
    if op == "add":
        return _add(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "move":
        source = parse_pointer(_require(operation, "from"))
        if source == path:
            _walk(document, source)
            return document
        if path[: len(source)] == source:
            raise JsonPatchError("cannot move a value into one of its own descendants")
        document, value = _remove(document, source)
        return _add(document, path, value)
    if op == "copy":
        source = parse_pointer(_require(operation, "from"))
        return _add(document, path, copy.deepcopy(_walk(document, source)))
    if op == "test":
        expected = _require(operation, "value")
        if not _json_equal(_walk(document, path), expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    raise JsonPatchError(f"unknown operation {op!r}")


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    The patch is atomic: if any operation fails, :class:`JsonPatchError` is
    raised and no change is visible to the caller.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return working
