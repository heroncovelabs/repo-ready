"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a sequence of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The caller's document is never mutated: the patch runs
against a deep copy, so if any operation fails the whole patch is rolled back
and :class:`JsonPatchError` is raised with the index of the failing operation.

JSON Pointers
-------------
A pointer is either ``""`` (the whole document) or a sequence of
``/``-prefixed reference tokens in which ``~1`` stands for ``/`` and ``~0``
for ``~``.  Any other use of ``~`` is rejected.  Array indices must be
``0`` or a decimal number without leading zeros; ``-`` refers to the slot
past the last element and is only accepted as the target of ``add``,
``move`` and ``copy``.

Comparisons made by ``test`` follow JSON semantics: ``true`` is not equal to
``1``, while ``1`` and ``1.0`` are equal.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_ESCAPE = re.compile(r"~(?![01])")
_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a pointer is malformed or a patch operation cannot apply.

    ``index`` is the position of the failing operation in the patch, or
    ``None`` when the error is not tied to a specific operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        if index is not None:
            message = f"operation {index}: {message}"
        super().__init__(message)
        self.index = index


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE.search(token):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    # ~1 must be decoded before ~0 so that "~01" becomes "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``.

    The returned value is the live object from ``document``, not a copy.
    """
    target = document
    for token in parse_pointer(pointer):
        target = _child(target, token, pointer)
    return target


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return ``document`` with every operation in ``patch`` applied.

    The input is left untouched.  If any operation fails, no partial result
    is returned and :class:`JsonPatchError` is raised.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} requires a {member!r} member")

    path = parse_pointer(operation["path"])
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]), operation["path"])
    if op == "remove":
        return _remove(document, path, operation["path"])[0]
    if op == "replace":
        document, _ = _remove(document, path, operation["path"])
        return _add(document, path, copy.deepcopy(operation["value"]), operation["path"])
    if op == "test":
        actual = resolve_pointer(document, operation["path"])
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(operation["from"])
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, operation["from"]))
        return _add(document, path, value, operation["path"])
    # move
    if path[: len(source)] == source and len(path) > len(source):
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    if path == source:
        resolve_pointer(document, operation["from"])
        return document
    document, value = _remove(document, source, operation["from"])
    return _add(document, path, value, operation["path"])


def _add(document: Any, path: list[str], value: Any, pointer: str) -> Any:
    if not path:
        return value
    parent = _parent(document, path, pointer)
    token = path[-1]
    if isinstance(parent, list):
        if token == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    else:
        parent[token] = value
    return document


def _remove(document: Any, path: list[str], pointer: str) -> tuple[Any, Any]:
    """Remove the target of ``path``; return the new document and the value."""
    if not path:
        return None, document
    parent = _parent(document, path, pointer)
    token = path[-1]
    if isinstance(parent, list):
        return document, parent.pop(_array_index(parent, token, pointer))
    if token not in parent:
        raise JsonPatchError(f"pointer {pointer!r} refers to a missing member")
    return document, parent.pop(token)


def _parent(document: Any, path: list[str], pointer: str) -> Any:
    parent = document
    for token in path[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not an object or array")
    return parent


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"pointer {pointer!r} refers to a missing member")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer)]
    raise JsonPatchError(f"pointer {pointer!r} traverses a scalar value")


def _array_index(array: list[Any], token: str, pointer: str, allow_end: bool = False) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"pointer {pointer!r} has invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"pointer {pointer!r} index {index} is out of range")
    return index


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
