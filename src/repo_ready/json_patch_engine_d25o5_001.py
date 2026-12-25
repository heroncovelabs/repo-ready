"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document built from
dicts, lists and scalars.  The patch is atomic: every operation runs against a
private deep copy, and the copy is only returned once all operations succeed.
If any operation fails, a :class:`JsonPatchError` is raised and the work done
so far is discarded, so the caller's document is never mutated and no
partially patched result escapes.

Pointers follow RFC 6901: ``""`` is the whole document, every other pointer
starts with ``/`` and its reference tokens are unescaped by turning ``~1``
into ``/`` and then ``~0`` into ``~``.  Any other ``~`` sequence is rejected.
Array indices must be ``0`` or a decimal number without leading zeros; ``-``
(the position past the last element) is only accepted as an ``add`` target.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_BAD_ESCAPE = re.compile(r"~(?![01])")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_VALUE_OPS = frozenset({"add", "replace", "test"})
_FROM_OPS = frozenset({"move", "copy"})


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
        if _BAD_ESCAPE.search(raw):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references inside ``document``.

    The document is only read, never modified.
    """
    target = document
    for token in parse_pointer(pointer):
        target = _child(target, token, pointer)
    return target


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    Raises :class:`JsonPatchError` if any operation fails; in that case no
    operation takes effect and ``document`` is left untouched.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return working


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _require(operation, "path")
    if op in _VALUE_OPS:
        _require(operation, "value")
    if op in _FROM_OPS:
        _require(operation, "from")

    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        document, _ = _remove(document, path)
        return document
    if op == "replace":
        resolve_pointer(document, path)
        if path == "":
            return copy.deepcopy(operation["value"])
        document, _ = _remove(document, path)
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "move":
        source = operation["from"]
        from_tokens = parse_pointer(source)
        path_tokens = parse_pointer(path)
        if from_tokens == path_tokens:
            resolve_pointer(document, source)
            return document
        if path_tokens[: len(from_tokens)] == from_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        document, value = _remove(document, source)
        return _add(document, path, value)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, operation["from"]))
        return _add(document, path, value)
    # op == "test"
    actual = resolve_pointer(document, path)
    if not _json_equal(actual, operation["value"]):
        raise JsonPatchError(f"test failed at {path!r}")
    return document


def _require(operation: dict[str, Any], member: str) -> Any:
    if member not in operation:
        raise JsonPatchError(f"{operation['op']!r} operation requires {member!r}")
    value = operation[member]
    if member in ("path", "from") and not isinstance(value, str):
        raise JsonPatchError(f"{member!r} must be a string")
    return value


def _add(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    else:
        index = len(parent) if key == "-" else _array_index(key, len(parent) + 1, pointer)
        parent.insert(index, value)
    return document


def _remove(document: Any, pointer: str) -> tuple[Any, Any]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} not found at {pointer!r}")
        return document, parent.pop(key)
    return document, parent.pop(_array_index(key, len(parent), pointer))


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not an object or array")
    return parent


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found at {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), pointer)]
    raise JsonPatchError(f"cannot traverse into a scalar at {pointer!r}")


def _array_index(token: str, limit: int, pointer: str) -> int:
    """Parse ``token`` as an array index that must be below ``limit``."""
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    if index >= limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    numbers = (int, float)
    comparable = type(left) is type(right) or (
        isinstance(left, numbers) and isinstance(right, numbers)
    )
    return comparable and left == right
