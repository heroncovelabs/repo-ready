"""Apply RFC 6902 JSON Patch documents using RFC 6901 JSON Pointers.

:func:`apply_patch` works on a private copy of the document and returns that
copy only when every operation has succeeded.  A failing operation raises, the
copy is discarded and the caller's document and patch are left untouched, so a
patch is applied either completely or not at all.

Rules
-----
* A pointer is ``""`` (the whole document) or starts with ``/``.  Inside a
  token ``~1`` means ``/`` and ``~0`` means ``~``; any other use of ``~`` is
  invalid.
* Only dicts and lists can be traversed.  An array index is ``0`` or ASCII
  digits without a leading zero.  ``-`` names the position after the last
  element and is only usable as the destination of ``add``, ``move`` or
  ``copy``.
* The parent of a destination must already exist.
* The whole document can be added or replaced but not removed.
* ``move`` cannot move a location into one of its own children.
* ``test`` compares JSON values: booleans never equal numbers, while ``1``
  equals ``1.0``.
* Members of an operation that its ``op`` does not define are ignored.

Only the Python standard library is used; results are fully deterministic.
"""

import copy

__all__ = [
    "JsonPatchError",
    "JsonPatchTestError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
    "unescape_token",
]

_DIGITS = frozenset("0123456789")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is invalid or does not resolve."""


class JsonPatchTestError(JsonPatchError):
    """Raised when a ``test`` operation does not match."""


def unescape_token(token: str) -> str:
    """Decode one reference token, turning ``~1`` into ``/`` and ``~0`` into ``~``.

    Raises :class:`JsonPointerError` for a ``~`` not followed by ``0`` or ``1``.
    """
    first, *rest = token.split("~")
    decoded = [first]
    for part in rest:
        if not part.startswith(("0", "1")):
            raise JsonPointerError(f"invalid escape in token {token!r}")
        decoded.append(("~" if part[0] == "0" else "/") + part[1:])
    return "".join(decoded)


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens.

    Raises :class:`JsonPointerError` when ``pointer`` is not a string, is
    non-empty without a leading ``/`` or holds an invalid escape.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(token) for token in pointer[1:].split("/")]


def _array_index(token: str, length: int, *, insert: bool = False) -> int:
    """Return the list position named by ``token``.

    With ``insert`` the position may equal ``length`` and ``-`` is accepted.
    """
    if token == "-":
        if insert:
            return length
        raise JsonPointerError("array index '-' does not name an existing element")
    if not token or not _DIGITS.issuperset(token) or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index {token!r}")
    limit = length if insert else length - 1
    # Comparing digit counts first avoids converting arbitrarily long strings.
    if len(token) > len(str(length)) or int(token) > limit:
        raise JsonPointerError(f"array index {token} is out of range for length {length}")
    return int(token)


def _child_key(container: object, token: str) -> str | int:
    """Return the key or index of the existing child ``token`` of ``container``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} does not exist")
        return token
    if isinstance(container, list):
        return _array_index(token, len(container))
    raise JsonPointerError(f"cannot look up {token!r} in {type(container).__name__}")


def _walk(document: object, tokens: list[str]) -> object:
    """Return the value (not a copy) found by following ``tokens``."""
    for token in tokens:
        document = document[_child_key(document, token)]
    return document


def _clone(value: object) -> object:
    """Deep-copy ``value`` so that no two locations share a container."""
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def resolve_pointer(document: object, pointer: str) -> object:
    """Return a copy of the value that ``pointer`` references in ``document``.

    Raises :class:`JsonPointerError` when the pointer is invalid or the
    referenced location does not exist.
    """
    return _clone(_walk(document, parse_pointer(pointer)))


def _add(document: object, tokens: list[str], value: object) -> object:
    """Insert ``value`` at ``tokens`` and return the resulting document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(token, len(parent), insert=True), value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to {type(parent).__name__}")
    return document


def _remove(document: object, tokens: list[str]) -> object:
    """Delete the value at ``tokens`` from ``document`` and return that value."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _walk(document, tokens[:-1])
    return parent.pop(_child_key(parent, tokens[-1]))


def _replace(document: object, tokens: list[str], value: object) -> object:
    """Overwrite the existing value at ``tokens`` and return the document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    parent[_child_key(parent, tokens[-1])] = value
    return document


def _json_equal(left: object, right: object) -> bool:
    """Compare two values with the equality rules of RFC 6902 section 4.6."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_json_equal(item, right[key]) for key, item in left.items())
        )
    if isinstance(left, list):
        return (
            isinstance(right, list)
            and len(left) == len(right)
            and all(map(_json_equal, left, right))
        )
    return left == right


def _member(operation: dict, name: str) -> object:
    if name not in operation:
        raise JsonPatchError(f"missing {name!r} member")
    return operation[name]


def _apply_operation(document: object, operation: object) -> object:
    """Apply one operation to ``document`` and return the resulting document."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = _member(operation, "op")
    if op not in ("add", "remove", "replace", "move", "copy", "test"):
        raise JsonPatchError(f"unknown op {op!r}")
    tokens = parse_pointer(_member(operation, "path"))

    if op == "add":
        return _add(document, tokens, _clone(_member(operation, "value")))
    if op == "replace":
        return _replace(document, tokens, _clone(_member(operation, "value")))
    if op == "remove":
        _remove(document, tokens)
        return document
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(_walk(document, tokens), expected):
            raise JsonPatchTestError(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(_member(operation, "from"))
    value = _walk(document, source)
    if op == "copy":
        return _add(document, tokens, _clone(value))
    if source == tokens:
        return document
    if tokens[: len(source)] == source:
        raise JsonPatchError("cannot move a location into its own child")
    _remove(document, source)
    return _add(document, tokens, value)


def apply_patch(document: object, patch: list) -> object:
    """Return a new document with every operation of ``patch`` applied in order.

    Args:
        document: The JSON value to patch.  It is never mutated.
        patch: A list of RFC 6902 operation objects.  It is never mutated.

    Returns:
        The patched copy of ``document``.

    Raises:
        JsonPatchError: The patch is not a list, an operation is malformed or
            it cannot be applied.
        JsonPointerError: A pointer is invalid or does not resolve.
        JsonPatchTestError: A ``test`` operation does not match.

    Errors raised by an operation name its zero-based position in ``patch``.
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
