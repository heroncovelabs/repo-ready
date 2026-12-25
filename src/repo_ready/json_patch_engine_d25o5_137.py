"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The caller's document is never mutated: operations run
against a deep copy, so a failure part-way through a patch leaves the input
untouched and no partial result escapes (atomic rollback).

JSON Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to
``/`` and ``~0`` to ``~`` (in that order, per RFC 6901) and rejects any other
use of ``~``.  Array indices must be ``0`` or a decimal number without leading
zeros; ``-`` (one past the end) is only accepted as an ``add`` target.

``test`` compares values with JSON semantics: ``1`` equals ``1.0``, but
booleans never equal numbers.

Only the Python standard library is used.
"""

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

_BAD_ESCAPE = re.compile(r"~(?![01])")


class JsonPointerError(ValueError):
    """Raised when a JSON Pointer is malformed or cannot be resolved."""


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or one of its operations fails."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE.search(raw):
            raise JsonPointerError(f"invalid escape in pointer token {raw!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(container: list, token: str, *, allow_end: bool) -> int:
    """Return the list index for ``token``; ``allow_end`` permits ``len``."""
    if token == "-":
        if allow_end:
            return len(container)
        raise JsonPointerError("'-' is only valid as an add target")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range (length {len(container)})")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into scalar with token {token!r}")


def _walk(document: Any, tokens: list[str]) -> Any:
    current = document
    for token in tokens:
        current = _child(current, token)
    return current


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``.

    The returned value is a deep copy, so the caller's document cannot be
    mutated through it.
    """
    return copy.deepcopy(_walk(document, parse_pointer(pointer)))


def _json_equal(left: Any, right: Any) -> bool:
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
        raise JsonPointerError(f"cannot add member {token!r} to a scalar")
    return document


def _remove(document: Any, tokens: list[str]) -> tuple[Any, Any]:
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found")
        return document, parent.pop(token)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(parent, token, allow_end=False))
    raise JsonPointerError(f"cannot remove member {token!r} from a scalar")


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found")
        parent[token] = value
    elif isinstance(parent, list):
        parent[_array_index(parent, token, allow_end=False)] = value
    else:
        raise JsonPointerError(f"cannot replace member {token!r} of a scalar")
    return document


def _require(operation: dict, member: str) -> Any:
    if member not in operation:
        raise JsonPatchError(f"operation {operation.get('op')!r} is missing {member!r}")
    return operation[member]


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("each operation must be an object")
    op = _require(operation, "op")
    tokens = parse_pointer(_require(operation, "path"))

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_require(operation, "value")))
    if op == "remove":
        return _remove(document, tokens)[0]
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(_require(operation, "value")))
    if op == "test":
        expected = _require(operation, "value")
        if not _json_equal(_walk(document, tokens), expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    if op == "move":
        source = parse_pointer(_require(operation, "from"))
        if source == tokens:
            _walk(document, source)
            return document
        if tokens[: len(source)] == source:
            raise JsonPatchError("cannot move a value into one of its own descendants")
        document, value = _remove(document, source)
        return _add(document, tokens, value)
    if op == "copy":
        source = parse_pointer(_require(operation, "from"))
        value = copy.deepcopy(_walk(document, source))
        return _add(document, tokens, value)
    raise JsonPatchError(f"unknown operation {op!r}")


def apply_patch(document: Any, patch: list) -> Any:
    """Apply ``patch`` to ``document`` and return the patched result.

    The input is never mutated.  If any operation fails, a
    :class:`JsonPatchError` or :class:`JsonPointerError` is raised and no
    partial result is produced.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPointerError as exc:
            raise JsonPointerError(f"operation {index}: {exc}") from exc
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from exc
    return working
