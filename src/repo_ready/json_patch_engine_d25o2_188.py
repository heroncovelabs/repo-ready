"""Apply RFC 6902 JSON Patch documents atomically.

Locations are RFC 6901 JSON Pointers over documents built from dicts, lists
and scalar values.  :func:`apply_patch` works on a private copy of the
document, so the caller's document and patch are never mutated: either every
operation succeeds and the patched copy is returned, or an error is raised and
all changes are discarded.

Pointer rules
-------------
The empty string addresses the whole document; any other pointer starts with
``/``.  In each token ``~1`` decodes to ``/`` and then ``~0`` to ``~``; any
other use of ``~`` is invalid.  An array token is ``0`` or ASCII digits without
a leading zero.  ``-`` names the position after the last element and is only
usable as the destination of ``add``, ``move`` and ``copy``.

Operation rules
---------------
``add``, ``move`` and ``copy`` need an existing parent; ``remove``,
``replace``, ``test`` and every ``from`` need an existing target.  The whole
document cannot be removed.  ``move`` rejects a ``from`` that is a proper
prefix of ``path``.  ``test`` compares by JSON type: booleans never equal
numbers, while ``1`` equals ``1.0``.  Unknown operation members are ignored.

Only the Python standard library is used; results are fully deterministic.
"""

import copy

__all__ = [
    "JsonPatchError",
    "JsonPatchTestFailed",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_DIGITS = frozenset("0123456789")


class JsonPatchError(ValueError):
    """A patch is malformed or one of its operations cannot be applied."""


class JsonPointerError(JsonPatchError):
    """A JSON Pointer is malformed or does not address a usable location."""


class JsonPatchTestFailed(JsonPatchError):
    """A ``test`` operation found a value different from the expected one."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into its unescaped reference tokens.

    Raises :class:`JsonPointerError` when ``pointer`` is not a string, is
    non-empty without a leading ``/``, or contains an invalid ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a str, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        # Removing every valid escape leaves a "~" only if one was invalid.
        if "~" in raw.replace("~0", "").replace("~1", ""):
            raise JsonPointerError(f"invalid '~' escape in pointer: {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, length: int, *, insert: bool = False) -> int:
    """Return the list index named by ``token``.

    With ``insert`` true, ``length`` itself (also spelled ``-``) is allowed.
    """
    if insert and token == "-":
        return length
    if not token or not _DIGITS.issuperset(token) or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index: {token!r}")
    limit = length if insert else length - 1
    # Compare digit counts first: int() refuses extremely long strings.
    if len(token) > len(str(length)) or int(token) > limit:
        raise JsonPointerError(f"array index out of range: {token}")
    return int(token)


def _child_key(container: object, token: str) -> str | int:
    """Return the key or index of the existing member ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member not found: {token!r}")
        return token
    if isinstance(container, list):
        return _array_index(token, len(container))
    raise JsonPointerError(
        f"cannot look up {token!r} in a {type(container).__name__} value"
    )


def _walk(document: object, tokens: list[str]) -> object:
    for token in tokens:
        document = document[_child_key(document, token)]
    return document


def resolve_pointer(document: object, pointer: str) -> object:
    """Return the value at ``pointer`` in ``document`` without modifying it.

    The returned value is the object held by ``document``, not a copy.  Raises
    :class:`JsonPointerError` for a malformed or unresolvable pointer.
    """
    return _walk(document, parse_pointer(pointer))


def _clone(value: object) -> object:
    """Deep copy ``value`` as a tree, so repeated containers become independent."""
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _json_equal(left: object, right: object) -> bool:
    """Compare two values using RFC 6902 ``test`` equality."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(item, right[key]) for key, item in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _add(document: object, tokens: list[str], value: object) -> object:
    """Add ``value`` at ``tokens`` and return the (possibly new) document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(token, len(parent), insert=True), value)
    else:
        raise JsonPointerError(f"cannot add to a {type(parent).__name__} value")
    return document


def _remove(document: object, tokens: list[str]) -> object:
    """Remove the value at ``tokens`` from ``document`` and return it."""
    if not tokens:
        raise JsonPointerError("cannot remove the whole document")
    parent = _walk(document, tokens[:-1])
    return parent.pop(_child_key(parent, tokens[-1]))


def _member(operation: dict, name: str) -> object:
    if name not in operation:
        raise JsonPatchError(f"missing {name!r} member")
    return operation[name]


def _apply_operation(document: object, operation: object) -> object:
    """Apply one operation to ``document`` and return the resulting document."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be a dict, got {type(operation).__name__}")
    op = _member(operation, "op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown op: {op!r}")
    path = parse_pointer(_member(operation, "path"))

    if op == "add":
        return _add(document, path, _clone(_member(operation, "value")))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        value = _clone(_member(operation, "value"))
        if not path:
            return value
        parent = _walk(document, path[:-1])
        parent[_child_key(parent, path[-1])] = value
        return document
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(_walk(document, path), expected):
            raise JsonPatchTestFailed(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(_member(operation, "from"))
    value = _walk(document, source)
    if op == "copy":
        return _add(document, path, _clone(value))
    if source == path:
        return document
    if path[: len(source)] == source:
        raise JsonPointerError("cannot move a value into its own descendant")
    _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: object, patch: list) -> object:
    """Return a copy of ``document`` with every operation in ``patch`` applied.

    Args:
        document: The JSON-like value to patch; it is never modified.
        patch: A list of RFC 6902 operation dicts, applied in order.

    Returns:
        The patched document, sharing no containers with ``document`` or
        ``patch``.

    Raises:
        JsonPatchTestFailed: A ``test`` operation did not match.
        JsonPointerError: A pointer is malformed or cannot be used, including
            bad array indices, missing parents and moves into a descendant.
        JsonPatchError: The patch or an operation is otherwise malformed.  It
            is the base class of the two errors above.

        Errors raised by an operation name its 0-based position in ``patch``.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = _clone(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {position}: {exc}") from exc
    return result
