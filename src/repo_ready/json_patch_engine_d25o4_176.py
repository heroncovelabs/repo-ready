"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a deep copy of the input
document and returns the patched copy.  The caller's document and patch are
never mutated, so a patch is atomic: if any operation fails, a
:class:`JsonPatchError` is raised and no partial change is visible.

Pointers
--------
A pointer is either ``""`` (the whole document) or a sequence of
``/``-prefixed reference tokens in which ``~1`` decodes to ``/`` and ``~0``
to ``~``.  Any other ``~`` sequence is rejected.  Array tokens must be
``0`` or a decimal integer without leading zeros; ``-`` refers to the
position after the last element and is only valid as an ``add`` target.

The ``test`` operation compares values by JSON semantics, so ``true`` is not
equal to ``1`` and ``1`` is equal to ``1.0``.

Only the Python standard library is used.
"""

import copy
import re

__all__ = ["JsonPatchError", "JsonPointerError", "apply_patch", "parse_pointer", "resolve_pointer"]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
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
    """Split ``pointer`` into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw):
            raise JsonPointerError(f"invalid escape sequence in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, array: list, pointer: str, *, allow_end: bool) -> int:
    """Return the list index named by ``token``.

    With ``allow_end`` (``add`` targets) the index may equal the length and
    ``-`` means append; otherwise it must name an existing element.
    """
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPointerError(f"'-' does not name an existing element in {pointer!r}")
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def _child(container, token: str, pointer: str):
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, pointer, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into a scalar at {pointer!r}")


def _walk(document, tokens: list[str], pointer: str):
    for token in tokens:
        document = _child(document, token, pointer)
    return document


def resolve_pointer(document, pointer: str):
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    return _walk(document, parse_pointer(pointer), pointer)


def _parent(document, pointer: str):
    """Return ``(parent_container, last_token)`` for a non-root ``pointer``."""
    tokens = parse_pointer(pointer)
    parent = _walk(document, tokens[:-1], pointer)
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
        parent.insert(_array_index(token, parent, pointer, allow_end=True), value)
    return document


def _remove(document, pointer: str):
    """Remove the value at ``pointer`` and return ``(document, removed)``."""
    if pointer == "":
        raise JsonPatchError("cannot remove the whole document")
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        return document, parent.pop(token)
    return document, parent.pop(_array_index(token, parent, pointer, allow_end=False))


def _replace(document, pointer: str, value):
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        parent[token] = value
    else:
        parent[_array_index(token, parent, pointer, allow_end=False)] = value
    return document


def _json_equal(left, right) -> bool:
    """Compare two values by JSON semantics (booleans are not numbers)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _apply_operation(document, operation: dict):
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown operation {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} operation is missing {member!r}")

    path = operation["path"]
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(resolve_pointer(document, path), operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = operation["from"]
    if op == "copy":
        return _add(document, path, copy.deepcopy(resolve_pointer(document, source)))
    from_tokens = parse_pointer(source)
    path_tokens = parse_pointer(path)
    if from_tokens == path_tokens:
        resolve_pointer(document, source)
        return document
    if path_tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document, patch: list):
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` (or its subclass :class:`JsonPointerError`)
    if the patch is malformed or any operation fails; in that case nothing is
    applied and the caller's ``document`` is left untouched.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = copy.deepcopy(document)
    for operation in patch:
        result = _apply_operation(result, operation)
    return result
