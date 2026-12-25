"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` applies a list of operations to a JSON-like document made
of dicts, lists, strings, numbers, booleans and ``None``.  The patch is
applied to a deep copy, so the caller's document is never mutated, and it is
atomic: when any operation fails (including a failed ``test``), a
:class:`JsonPatchError` is raised and none of the earlier operations take
effect.

Pointers
--------
A pointer is either ``""`` (the whole document) or a sequence of ``/``
prefixed reference tokens in which ``~1`` stands for ``/`` and ``~0`` for
``~``.  Any other use of ``~`` is rejected.  An array index must be ``0`` or a
decimal number without leading zeros; ``-`` names the slot past the last
element and is only valid as the target of ``add`` (or the ``path`` of
``move``/``copy``).

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` follow
RFC 6902.  The parent of every target must exist, ``move`` may not put a
value inside itself, and ``test`` compares values by JSON semantics, so
``1 == 1.0`` but ``True != 1``.
"""

import copy

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_MISSING = object()


class JsonPatchError(ValueError):
    """Raised when a pointer is malformed or a patch cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        stripped = raw.replace("~0", "").replace("~1", "")
        if "~" in stripped:
            raise JsonPatchError(f"invalid '~' escape in pointer {pointer!r}")
        # ``~1`` must be decoded before ``~0`` so ``~01`` becomes ``~1``.
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, array: list, *, allow_end: bool) -> int:
    """Convert ``token`` to an index into ``array``.

    With ``allow_end`` the index may equal ``len(array)`` (``-`` means that
    slot); otherwise it must name an existing element.
    """
    size = len(array)
    if token == "-":
        if allow_end:
            return size
        raise JsonPatchError("'-' does not name an existing array element")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = size if allow_end else size - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range for length {size}")
    return index


def _child(container, token: str):
    """Return the value at ``token`` inside ``container`` or raise."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into {type(container).__name__} with {token!r}")


def _walk(document, tokens: list[str]):
    value = document
    for token in tokens:
        value = _child(value, token)
    return value


def resolve_pointer(document, pointer: str):
    """Return the value ``pointer`` refers to in ``document`` without copying."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left, right) -> bool:
    """Compare two values with JSON semantics (booleans are not numbers)."""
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
        parent.insert(_array_index(token, parent, allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add a member to {type(parent).__name__}")
    return document


def _remove(document, tokens: list[str]):
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found")
        return document, parent.pop(token)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(token, parent, allow_end=False))
    raise JsonPatchError(f"cannot remove a member from {type(parent).__name__}")


def _replace(document, tokens: list[str], value):
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    _child(parent, token)
    if isinstance(parent, list):
        parent[_array_index(token, parent, allow_end=False)] = value
    else:
        parent[token] = value
    return document


def _field(operation: dict, name: str):
    value = operation.get(name, _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"operation {operation.get('op')!r} is missing {name!r}")
    return value


def _apply_operation(document, operation):
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = _field(operation, "op")
    tokens = parse_pointer(_field(operation, "path"))

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_field(operation, "value")))
    if op == "remove":
        return _remove(document, tokens)[0]
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(_field(operation, "value")))
    if op == "move":
        source = parse_pointer(_field(operation, "from"))
        if source == tokens:
            _walk(document, source)
            return document
        if tokens[: len(source)] == source:
            raise JsonPatchError("cannot move a value into one of its own descendants")
        document, value = _remove(document, source)
        return _add(document, tokens, value)
    if op == "copy":
        source = parse_pointer(_field(operation, "from"))
        return _add(document, tokens, copy.deepcopy(_walk(document, source)))
    if op == "test":
        expected = _field(operation, "value")
        if not _json_equal(_walk(document, tokens), expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    raise JsonPatchError(f"unknown operation {op!r}")


def apply_patch(document, patch: list):
    """Apply ``patch`` to ``document`` and return the patched copy.

    Args:
        document: JSON-like value; it is never mutated.
        patch: List of RFC 6902 operation objects.

    Returns:
        The patched document, built from a deep copy of ``document``.

    Raises:
        JsonPatchError: When the patch is malformed or any operation fails;
            no partial result is ever returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return result
