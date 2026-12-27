"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies every operation of a patch (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a deep copy of the input
document and returns the result.  The caller's document is never mutated, so
a patch is atomic: if any operation fails, :class:`JsonPatchError` is raised
and the original document is left exactly as it was.

JSON Pointers must be empty (the whole document) or start with ``/``.  Each
reference token is unescaped with ``~1`` -> ``/`` and then ``~0`` -> ``~``;
any other ``~`` sequence is rejected.  Array indices must be ``0`` or a
decimal number without leading zeros.  ``-`` (one past the last element) is
only accepted as the target of ``add``, ``move`` and ``copy``.

Only the Python standard library is used.
"""

import copy
import re

__all__ = ["JsonPatchError", "JsonPointerError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or one of its operations fails."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or cannot be resolved."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens.

    ``""`` yields ``[]`` (the whole document).  Raises :class:`JsonPointerError`
    when ``pointer`` is not a string, does not start with ``/`` or contains a
    ``~`` that is not followed by ``0`` or ``1``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    if _ESCAPE_RE.search(pointer):
        raise JsonPointerError(f"invalid '~' escape in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def _array_index(array: list, token: str, pointer: str, *, allow_end: bool) -> int:
    """Return the list index named by ``token``.

    With ``allow_end`` the index may equal ``len(array)`` (also spelled ``-``),
    which is the insertion point for ``add``.
    """
    if token == "-" and allow_end:
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def _child(container, token: str, pointer: str):
    """Return the member of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into a scalar at {pointer!r}")


def resolve_pointer(document, pointer: str):
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def _parent(document, pointer: str):
    """Return ``(parent_container, last_token)`` for a non-root ``pointer``."""
    tokens = parse_pointer(pointer)
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return parent, tokens[-1]


def _add(document, pointer: str, value):
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    return document


def _remove(document, pointer: str):
    """Remove the value at ``pointer`` and return ``(document, removed)``."""
    if pointer == "":
        raise JsonPointerError("cannot remove the whole document")
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        return document, parent.pop(token)
    return document, parent.pop(_array_index(parent, token, pointer, allow_end=False))


def _replace(document, pointer: str, value):
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        parent[token] = value
    else:
        parent[_array_index(parent, token, pointer, allow_end=False)] = value
    return document


def _json_equal(left, right) -> bool:
    """Compare two JSON values, treating booleans as distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right


def _apply_operation(document, operation: dict, position: int):
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {position} must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"operation {position} has unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"operation {position} ({op}) is missing {member!r}")

    path = operation["path"]
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(resolve_pointer(document, path), operation["value"]):
            raise JsonPatchError(f"operation {position} (test) failed at {path!r}")
        return document

    source = operation["from"]
    from_tokens = parse_pointer(source)
    if op == "copy":
        return _add(document, path, copy.deepcopy(resolve_pointer(document, source)))
    path_tokens = parse_pointer(path)
    if path_tokens == from_tokens:
        resolve_pointer(document, source)
        return document
    if path_tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"operation {position} (move) cannot move {source!r} into its own child {path!r}")
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document, patch: list):
    """Apply the RFC 6902 ``patch`` to a copy of ``document`` and return it.

    The patch is atomic: on any failure :class:`JsonPatchError` (or its
    subclass :class:`JsonPointerError`) is raised and no partial result is
    exposed.  ``document`` itself is never modified.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        result = _apply_operation(result, operation, position)
    return result
