"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` runs every operation against a deep copy of the input, so
the caller's document is never mutated.  When any operation fails the working
copy is discarded and :class:`JsonPatchError` is raised: either the whole
patch applies or nothing does.

Pointers
--------
A pointer is ``""`` (the whole document) or a sequence of ``/``-prefixed
reference tokens in which ``~1`` stands for ``/`` and ``~0`` for ``~``.  Any
other ``~`` sequence is rejected.  An array index must be ``0`` or a decimal
number without leading zeros; ``-`` (one past the last element) is accepted
only as the target of ``add``.

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` follow RFC
6902.  The parent of every target must exist, ``move`` may not relocate a
value into one of its own descendants, and ``test`` compares values with JSON
semantics (``1`` does not equal ``true`` and ``1`` equals ``1.0``).

Only the Python standard library is used.
"""

import copy

__all__ = ["JsonPatchError", "JsonPointerError", "apply_patch", "parse_pointer", "resolve_pointer"]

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
    """Split ``pointer`` into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        stripped = raw.replace("~0", "").replace("~1", "")
        if "~" in stripped:
            raise JsonPointerError(f"invalid escape sequence in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, array: list, pointer: str, *, allow_end: bool) -> int:
    """Return the list index named by ``token``; ``allow_end`` admits ``len(array)``."""
    if token == "-" and allow_end:
        return len(array)
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def _child(container, token: str, pointer: str):
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found for pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, pointer, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into a scalar for pointer {pointer!r}")


def resolve_pointer(document, pointer: str):
    """Return the value at ``pointer`` inside ``document`` without modifying it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def _parent(document, pointer: str):
    """Return ``(parent, last_token)`` for a non-root ``pointer``."""
    tokens = parse_pointer(pointer)
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of pointer {pointer!r} is not a container")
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
        raise JsonPatchError("cannot remove the document root")
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found for pointer {pointer!r}")
        return document, parent.pop(token)
    return document, parent.pop(_array_index(token, parent, pointer, allow_end=False))


def _replace(document, pointer: str, value):
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found for pointer {pointer!r}")
        parent[token] = value
    else:
        parent[_array_index(token, parent, pointer, allow_end=False)] = value
    return document


def _json_equal(left, right) -> bool:
    """Compare two JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _apply_operation(document, operation):
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown operation {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} operation is missing {member!r}")
    path = operation["path"]
    parse_pointer(path)

    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(resolve_pointer(document, path), operation["value"]):
            raise JsonPatchError(f"test failed at pointer {path!r}")
        return document

    source = operation["from"]
    value = resolve_pointer(document, source)
    if op == "copy":
        return _add(document, path, copy.deepcopy(value))
    if path == source:
        return document
    if path.startswith(source + "/"):
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document, patch):
    """Apply the RFC 6902 ``patch`` to ``document`` and return the result.

    Args:
        document: Any JSON-compatible value; it is never modified.
        patch: A list of operation objects.

    Returns:
        The patched document, built from a deep copy of ``document``.

    Raises:
        JsonPatchError: When the patch is malformed or any operation fails
            (including a failed ``test``).  No partial result is produced.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from None
    return working
