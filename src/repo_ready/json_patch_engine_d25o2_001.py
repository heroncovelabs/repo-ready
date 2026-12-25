"""Apply RFC 6902 JSON Patch documents with atomic rollback.

Paths are RFC 6901 JSON Pointers: ``""`` addresses the whole document and
every other pointer is a sequence of ``/``-prefixed reference tokens in which
``~1`` stands for ``/`` and ``~0`` for ``~``.  Any other use of ``~`` is
rejected.

:func:`apply_patch` never mutates its arguments.  Operations run in order on
a deep copy of the document; if any operation fails (malformed operation,
unresolvable pointer, invalid array index, failed ``test``...) a
:class:`JsonPatchError` is raised and the caller's document is left exactly
as it was, so a patch either applies completely or not at all.

Array indices must be ``0`` or a decimal number without leading zeros.  The
``-`` token addresses the position after the last element and is only valid
as the target of ``add`` (and so of ``move``/``copy``).  ``move`` refuses to
relocate a value into one of its own descendants.

Only the Python standard library is used.
"""

import copy
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    return [_unescape(token, pointer) for token in pointer[1:].split("/")]


def _unescape(token: str, pointer: str) -> str:
    pieces = token.split("~")
    for piece in pieces[1:]:
        if not piece or piece[0] not in "01":
            raise JsonPatchError(f"invalid escape sequence in pointer {pointer!r}")
    # Replacing ~1 before ~0 keeps "~01" as the literal "~1".
    return token.replace("~1", "/").replace("~0", "~")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` without modifying ``document``."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found for pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into a scalar for pointer {pointer!r}")


def _array_index(array: list, token: str, pointer: str, *, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError(f"'-' does not address an existing element in {pointer!r}")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def _parent(document: Any, pointer: str) -> tuple[Any, str]:
    tokens = parse_pointer(pointer)
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of pointer {pointer!r} is not a container")
    return parent, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    return document


def _remove(document: Any, pointer: str) -> tuple[Any, Any]:
    if pointer == "":
        raise JsonPatchError("cannot remove the document root")
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found for pointer {pointer!r}")
        return document, parent.pop(token)
    return document, parent.pop(_array_index(parent, token, pointer, allow_end=False))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    numeric = (int, float)
    if isinstance(left, numeric) and isinstance(right, numeric):
        return left == right
    return type(left) is type(right) and left == right


def _require(operation: dict, member: str, index: int) -> Any:
    if member not in operation:
        raise JsonPatchError(f"operation {index} is missing {member!r}")
    return operation[member]


def _apply_operation(document: Any, operation: Any, index: int) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    op = _require(operation, "op", index)
    if op not in _OPERATIONS:
        raise JsonPatchError(f"operation {index} has unknown op {op!r}")
    path = _require(operation, "path", index)
    parse_pointer(path)

    if op == "add":
        return _add(document, path, copy.deepcopy(_require(operation, "value", index)))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        value = copy.deepcopy(_require(operation, "value", index))
        resolve_pointer(document, path)
        if path == "":
            return value
        document, _ = _remove(document, path)
        return _add(document, path, value)
    if op == "test":
        expected = _require(operation, "value", index)
        if not _json_equal(resolve_pointer(document, path), expected):
            raise JsonPatchError(f"test operation {index} failed at {path!r}")
        return document

    source = _require(operation, "from", index)
    source_tokens = parse_pointer(source)
    if op == "copy":
        return _add(document, path, copy.deepcopy(resolve_pointer(document, source)))
    # move
    if path == source:
        resolve_pointer(document, source)
        return document
    if parse_pointer(path)[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list) -> Any:
    """Return ``document`` with ``patch`` applied, leaving the input untouched.

    Raises :class:`JsonPatchError` if any operation fails; no partial result
    is ever exposed.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        working = _apply_operation(working, operation, index)
    return working
