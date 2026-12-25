"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document made of
dicts, lists and scalars.  The caller's document is never mutated: the patch
runs against a deep copy, and if any operation fails the copy is discarded
and :class:`JsonPatchError` is raised, so a patch either applies completely
or not at all.

JSON Pointers are parsed by :func:`parse_pointer`.  ``""`` addresses the
whole document; any other pointer must start with ``/``.  Within a token
``~1`` decodes to ``/`` and ``~0`` to ``~``; any other ``~`` sequence is
rejected.  Array indices must be ``0`` or a decimal number without leading
zeros, and ``-`` (the position past the last element) is accepted only as
the final token of an ``add`` target.

Comparisons in ``test`` follow JSON semantics: ``true`` is not equal to
``1``, while ``1`` and ``1.0`` are equal numbers.

Only the Python standard library is used.
"""

import copy
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_REQUIRED_MEMBERS = {
    "add": ("value",),
    "remove": (),
    "replace": ("value",),
    "move": ("from",),
    "copy": ("from",),
    "test": ("value",),
}


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"JSON Pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"JSON Pointer {pointer!r} must be empty or start with '/'")
    return [_unescape(token, pointer) for token in pointer[1:].split("/")]


def _unescape(token: str, pointer: str) -> str:
    parts = token.split("~")
    decoded = [parts[0]]
    for part in parts[1:]:
        if part[:1] == "0":
            decoded.append("~" + part[1:])
        elif part[:1] == "1":
            decoded.append("/" + part[1:])
        else:
            raise JsonPatchError(f"JSON Pointer {pointer!r} has an invalid '~' escape")
    return "".join(decoded)


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` addresses in ``document`` without copying it."""
    return _resolve(document, parse_pointer(pointer), pointer)


def _resolve(document: Any, tokens: list[str], pointer: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path {pointer!r}: member {token!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, pointer)]
        else:
            raise JsonPatchError(f"path {pointer!r}: cannot traverse into a scalar value")
    return current


def _array_index(array: list, token: str, pointer: str, *, allow_end: bool = False) -> int:
    """Convert ``token`` to a list index; ``allow_end`` permits ``len(array)`` and ``-``."""
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError(f"path {pointer!r}: '-' is only valid as an add target")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"path {pointer!r}: invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"path {pointer!r}: array index {index} is out of range")
    return index


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    try:
        parent = _resolve(document, tokens[:-1], pointer)
    except JsonPatchError as exc:
        raise JsonPatchError(f"path {pointer!r}: parent does not exist ({exc})") from None
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"path {pointer!r}: parent is not an object or array")
    return parent


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_array_index(parent, tokens[-1], pointer, allow_end=True), value)
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> tuple[Any, Any]:
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"path {pointer!r}: member {tokens[-1]!r} does not exist")
        return document, parent.pop(tokens[-1])
    return document, parent.pop(_array_index(parent, tokens[-1], pointer))


def _replace(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"path {pointer!r}: member {tokens[-1]!r} does not exist")
        parent[tokens[-1]] = value
    else:
        parent[_array_index(parent, tokens[-1], pointer)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return left == right


def _validate_operation(index: int, operation: Any) -> str:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    op = operation.get("op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"operation {index} has unknown op {op!r}")
    for member in ("path",) + _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"operation {index} ({op}) is missing {member!r}")
    return op


def _apply_operation(document: Any, op: str, operation: dict) -> Any:
    pointer = operation["path"]
    tokens = parse_pointer(pointer)
    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]), pointer)
    if op == "remove":
        return _remove(document, tokens, pointer)[0]
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(operation["value"]), pointer)
    if op == "test":
        if not _json_equal(_resolve(document, tokens, pointer), operation["value"]):
            raise JsonPatchError(f"test failed at path {pointer!r}")
        return document
    source = operation["from"]
    source_tokens = parse_pointer(source)
    if op == "copy":
        value = copy.deepcopy(_resolve(document, source_tokens, source))
        return _add(document, tokens, value, pointer)
    if tokens == source_tokens:
        _resolve(document, source_tokens, source)
        return document
    if tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {pointer!r}")
    document, value = _remove(document, source_tokens, source)
    return _add(document, tokens, value, pointer)


def apply_patch(document: Any, patch: list) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    The patch is atomic: if any operation fails, :class:`JsonPatchError` is
    raised and no partial result escapes.  ``document`` is never modified.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        op = _validate_operation(index, operation)
        try:
            result = _apply_operation(result, op, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({op}) failed: {exc}") from None
    return result
