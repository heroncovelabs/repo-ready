"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

Pointers
--------
A pointer is either ``""`` (the whole document) or a sequence of
``/``-prefixed reference tokens.  Inside a token ``~1`` decodes to ``/`` and
``~0`` decodes to ``~`` (in that order, so ``~01`` is the literal ``~1``);
any other ``~`` sequence is rejected.  Array tokens must be ``0`` or a
decimal number without leading zeros; ``-`` (one past the last element) is
only accepted as the target of ``add``.

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` follow
RFC 6902.  The parent of every target must exist, array indices must be in
range, and ``move`` may not relocate a value into one of its own
descendants.  ``test`` compares JSON values strictly: ``true`` never equals
``1`` although ``1`` equals ``1.0``.

Atomicity
---------
:func:`apply_patch` works on a deep copy of the document and only returns it
once every operation has succeeded.  Any failure raises
:class:`JsonPatchError` and discards the partial copy, so the caller's
document is never modified, whether the patch succeeds or fails.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_NEEDS_VALUE = frozenset({"add", "replace", "test"})
_NEEDS_FROM = frozenset({"move", "copy"})
_BAD_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a pointer is malformed or a patch cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _BAD_ESCAPE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    return [raw.replace("~1", "/").replace("~0", "~") for raw in pointer[1:].split("/")]


def _array_index(token: str, array: list, *, allow_end: bool) -> int:
    """Return the list index named by ``token``, validating its range."""
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError("array index '-' is only valid for 'add'")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} is out of range")
    return index


def _child(container: Any, token: str) -> Any:
    """Return the existing member of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into scalar with token {token!r}")


def _walk(document: Any, tokens: list[str]) -> Any:
    value = document
    for token in tokens:
        value = _child(value, token)
    return value


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` without modifying ``document``."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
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
        parent.insert(_array_index(token, parent, allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add member {token!r} to a scalar")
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
        return document, parent.pop(_array_index(token, parent, allow_end=False))
    raise JsonPatchError(f"cannot remove member {token!r} from a scalar")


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
        parent[_array_index(token, parent, allow_end=False)] = value
    else:
        raise JsonPatchError(f"cannot replace member {token!r} of a scalar")
    return document


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("each operation must be an object")
    op = operation.get("op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown operation {op!r}")
    if "path" not in operation:
        raise JsonPatchError(f"'{op}' operation requires 'path'")
    if op in _NEEDS_VALUE and "value" not in operation:
        raise JsonPatchError(f"'{op}' operation requires 'value'")
    if op in _NEEDS_FROM and "from" not in operation:
        raise JsonPatchError(f"'{op}' operation requires 'from'")
    path = parse_pointer(operation["path"])

    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_walk(document, path), operation["value"]):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(operation["from"])
    if op == "copy":
        return _add(document, path, copy.deepcopy(_walk(document, source)))
    if source == path:
        _walk(document, source)
        return document
    if path[: len(source)] == source:
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list) -> Any:
    """Apply ``patch`` atomically and return the patched copy of ``document``.

    The input document is never mutated.  If any operation fails, a
    :class:`JsonPatchError` is raised and none of the patch takes effect.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from exc
    return working
