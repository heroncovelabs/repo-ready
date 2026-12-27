"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  Application is atomic: every operation runs against a
deep copy of the input, so if any operation fails a :class:`JsonPatchError`
is raised, the partial work is discarded and the caller's document is left
exactly as it was.

JSON Pointers are parsed by :func:`parse_pointer`, which validates the syntax
and unescapes ``~1`` to ``/`` and ``~0`` to ``~`` (in that order, as RFC 6901
requires).  Array indices must be ``0`` or a decimal number without leading
zeros; ``-`` names the slot past the last element and is only accepted as the
target of ``add`` (and of ``move``/``copy``, which add).

The ``test`` operation compares values by JSON semantics: ``1`` equals
``1.0``, but booleans never equal numbers.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_INVALID_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _INVALID_ESCAPE.search(raw):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` without modifying ``document``."""
    return _resolve_tokens(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` if any operation fails; in that case no
    change from the patch is visible and ``document`` is untouched.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in OPERATIONS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _member(operation, "path")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_member(operation, "value")), path)
    if op == "remove":
        return _remove(document, tokens, path)[0]
    if op == "replace":
        value = copy.deepcopy(_member(operation, "value"))
        if not tokens:
            return value
        document = _remove(document, tokens, path)[0]
        return _add(document, tokens, value, path)
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(_resolve_tokens(document, tokens, path), expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = _member(operation, "from")
    source_tokens = parse_pointer(source)
    if op == "copy":
        value = copy.deepcopy(_resolve_tokens(document, source_tokens, source))
        return _add(document, tokens, value, path)
    # move
    if tokens[: len(source_tokens)] == source_tokens and len(tokens) > len(source_tokens):
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    if tokens == source_tokens:
        _resolve_tokens(document, source_tokens, source)
        return document
    document, value = _remove(document, source_tokens, source)
    return _add(document, tokens, value, path)


def _member(operation: dict[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"{operation.get('op')!r} operation requires {name!r}")
    return operation[name]


def _resolve_tokens(document: Any, tokens: list[str], pointer: str) -> Any:
    value = document
    for token in tokens:
        value = _child(value, token, pointer)
    return value


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found for pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        index = _array_index(token, len(container), pointer)
        if index >= len(container):
            raise JsonPatchError(f"index {token!r} out of range for pointer {pointer!r}")
        return container[index]
    raise JsonPatchError(f"cannot traverse into a scalar for pointer {pointer!r}")


def _array_index(token: str, length: int, pointer: str, allow_end: bool = False) -> int:
    if token == "-":
        if allow_end:
            return length
        raise JsonPatchError(f"'-' is not a valid index here for pointer {pointer!r}")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} for pointer {pointer!r}")
    return int(token)


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = _resolve_tokens(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not an object or array")
    return parent


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    else:
        index = _array_index(token, len(parent), pointer, allow_end=True)
        if index > len(parent):
            raise JsonPatchError(f"index {token!r} out of range for pointer {pointer!r}")
        parent.insert(index, value)
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> tuple[Any, Any]:
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found for pointer {pointer!r}")
        return document, parent.pop(token)
    index = _array_index(token, len(parent), pointer)
    if index >= len(parent):
        raise JsonPatchError(f"index {token!r} out of range for pointer {pointer!r}")
    return document, parent.pop(index)


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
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
