"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON-compatible document
made of dicts, lists and scalars.  The caller's document is never mutated:
the patch runs against a deep copy that is only returned when every
operation succeeds, so a failure at any step leaves no partial changes
behind (atomic rollback).

Pointers follow RFC 6901: ``""`` addresses the whole document, every other
pointer starts with ``/`` and its reference tokens are unescaped with
``~1`` -> ``/`` and then ``~0`` -> ``~``.  Any other ``~`` sequence is
rejected.  Array tokens must be ``0`` or a decimal number without leading
zeros; ``-`` (one past the last element) is only valid as an ``add``
target.

``test`` compares values with JSON semantics: ``1`` equals ``1.0`` but
``true`` does not equal ``1``.

Only the Python standard library is used.
"""

import copy

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "PatchTestFailedError",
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


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


class PatchTestFailedError(JsonPatchError):
    """Raised when a ``test`` operation finds a different value."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped RFC 6901 reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        index = raw.find("~")
        while index != -1:
            if raw[index + 1 : index + 2] not in ("0", "1"):
                raise JsonPointerError(f"invalid escape sequence in pointer: {pointer!r}")
            index = raw.find("~", index + 2)
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(container: list, token: str, *, allow_end: bool) -> int:
    """Return the list index named by ``token``.

    With ``allow_end`` the index may equal ``len(container)`` (``-`` or an
    explicit number), which is the insertion point for ``add``.
    """
    if token == "-" and allow_end:
        return len(container)
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index: {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPointerError(f"array index out of range: {token!r}")
    return index


def _child(container, token: str):
    """Return the member of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member not found: {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into {type(container).__name__} with {token!r}")


def _walk(document, tokens: list[str]):
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document, pointer: str):
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left, right) -> bool:
    """Compare two JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _add(document, tokens: list[str], value):
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, token, allow_end=True), value)
    else:
        raise JsonPointerError(f"cannot add to {type(parent).__name__} with {token!r}")
    return document


def _remove(document, tokens: list[str]):
    """Remove the value at ``tokens``; return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPointerError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member not found: {token!r}")
        return document, parent.pop(token)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(parent, token, allow_end=False))
    raise JsonPointerError(f"cannot remove from {type(parent).__name__} with {token!r}")


def _apply_operation(document, operation):
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown operation: {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} operation is missing {member!r}")

    tokens = parse_pointer(operation["path"])
    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, tokens)[0]
    if op == "replace":
        _walk(document, tokens)
        if not tokens:
            return copy.deepcopy(operation["value"])
        document, _ = _remove(document, tokens)
        return _add(document, tokens, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_walk(document, tokens), operation["value"]):
            raise PatchTestFailedError(f"test failed at {operation['path']!r}")
        return document

    from_tokens = parse_pointer(operation["from"])
    if op == "copy":
        return _add(document, tokens, copy.deepcopy(_walk(document, from_tokens)))
    # move
    if from_tokens == tokens:
        _walk(document, tokens)
        return document
    if tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    document, value = _remove(document, from_tokens)
    return _add(document, tokens, value)


def apply_patch(document, patch: list) -> object:
    """Apply the RFC 6902 ``patch`` to ``document`` and return the result.

    Args:
        document: A JSON-compatible value.  It is never modified.
        patch: A list of operation objects.

    Returns:
        The patched document, sharing no mutable state with ``document`` or
        ``patch``.

    Raises:
        JsonPatchError: If the patch is malformed or an operation fails; no
            partial result is produced.  ``JsonPointerError`` and
            ``PatchTestFailedError`` are subclasses for pointer and ``test``
            failures.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for operation in patch:
        working = _apply_operation(working, operation)
    return working
