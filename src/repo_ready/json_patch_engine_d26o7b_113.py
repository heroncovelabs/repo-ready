"""Apply RFC 6902 JSON Patch documents with atomic rollback.

Pointers follow RFC 6901: a pointer is either ``""`` (the whole document) or a
sequence of ``/``-prefixed reference tokens in which ``~1`` stands for ``/``
and ``~0`` stands for ``~``.  Any other use of ``~`` is rejected.

Array tokens must be ``0`` or a decimal number without leading zeros.  The
special token ``-`` (one past the last element) is only accepted as the
target of ``add``, ``move`` and ``copy``.

:func:`apply_patch` never mutates the caller's document.  Operations are
applied to a deep copy, so when any operation fails the copy is discarded and
the caller sees either the fully patched result or a :class:`JsonPatchError`;
partial application is never observable.

Only the Python standard library is used.
"""

import copy
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPointerError(ValueError):
    """Raised for a malformed pointer or one that does not resolve."""


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or one of its operations fails.

    ``index`` is the position of the failing operation, or ``None`` when the
    patch itself is not a list.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message if index is None else f"operation {index}: {message}")
        self.index = index


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        position = raw.find("~")
        while position != -1:
            if raw[position + 1 : position + 2] not in ("0", "1"):
                raise JsonPointerError(f"pointer {pointer!r} has an invalid '~' escape")
            position = raw.find("~", position + 2)
        # Order matters: decoding ~0 first would turn "~01" into "/".
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, array: list, *, allow_end: bool) -> int:
    """Convert ``token`` to an index into ``array``.

    With ``allow_end`` the index may equal ``len(array)`` (written as ``-`` or
    as the explicit number), which is the insertion point for ``add``.
    """
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPointerError("'-' does not refer to an existing array element")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} is out of range (length {len(array)})")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, allow_end=False)]
    raise JsonPointerError(f"cannot reference {token!r} inside a scalar value")


def _resolve(document: Any, tokens: list[str]) -> Any:
    target = document
    for token in tokens:
        target = _child(target, token)
    return target


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``.

    The returned value is the object stored in ``document`` (not a copy).
    """
    return _resolve(document, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values as RFC 6902 ``test`` requires.

    Unlike ``==`` this keeps booleans distinct from the numbers 0 and 1.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    numbers = (int, float)
    if isinstance(left, numbers) and isinstance(right, numbers):
        return left == right
    return type(left) is type(right) and left == right


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(token, parent, allow_end=True), value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to a scalar value")
    return document


def _remove(document: Any, tokens: list[str]) -> Any:
    """Remove and return the value at ``tokens``."""
    if not tokens:
        raise JsonPointerError("cannot remove the whole document")
    parent = _resolve(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} does not exist")
        return parent.pop(token)
    if isinstance(parent, list):
        return parent.pop(_array_index(token, parent, allow_end=False))
    raise JsonPointerError(f"cannot remove {token!r} from a scalar value")


def _apply_operation(document: Any, operation: dict) -> Any:
    op = operation["op"]
    path = parse_pointer(operation["path"])
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        if not path:
            return copy.deepcopy(operation["value"])
        _resolve(document, path)  # the target must already exist
        _remove(document, path)
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_resolve(document, path), operation["value"]):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    source = parse_pointer(operation["from"])
    if op == "copy":
        return _add(document, path, copy.deepcopy(_resolve(document, source)))
    # move
    if len(path) > len(source) and path[: len(source)] == source:
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    if path == source:
        _resolve(document, source)
        return document
    return _add(document, path, _remove(document, source))


def _validate_operation(operation: Any, index: int) -> None:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object", index)
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}", index)
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} requires a {member!r} member", index)


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Return ``document`` with every operation of ``patch`` applied in order.

    ``document`` is never modified.  If any operation is malformed or fails,
    a :class:`JsonPatchError` is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        _validate_operation(operation, index)
        try:
            result = _apply_operation(result, operation)
        except (JsonPointerError, JsonPatchError) as exc:
            # Discarding ``result`` here is the rollback: the input is untouched.
            raise JsonPatchError(str(exc), index) from exc
    return result
