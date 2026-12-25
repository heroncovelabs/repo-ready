"""Apply RFC 6902 JSON Patch documents using RFC 6901 JSON Pointers.

Documents are the Python form of JSON: ``dict``, ``list``, ``str``, ``int``,
``float``, ``bool`` and ``None``.

:func:`apply_patch` is atomic.  It works on a private copy of the document, so
when any operation fails an exception is raised, the partial result is
discarded and the caller's document and patch are left untouched.

Every failure raises :class:`JsonPatchError` (a ``ValueError``) or one of its
subclasses: :class:`JsonPointerError` for a pointer that is malformed or does
not resolve, and :class:`JsonPatchTestError` for a failed ``test`` operation.

Choices where the RFCs leave room:

* Removing the whole document (``remove`` with path ``""``) is an error.
* Moving a location onto itself is a no-op, provided the location exists.
* Members of an operation that it does not use are ignored.

Only the Python standard library is used; results are fully deterministic.
"""

import copy
import re

__all__ = [
    "JsonPatchError",
    "JsonPatchTestError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
    "unescape_token",
]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a patch is invalid or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


class JsonPatchTestError(JsonPatchError):
    """Raised when a ``test`` operation does not match."""


def unescape_token(token: str) -> str:
    """Decode one reference token: ``~1`` becomes ``/`` and ``~0`` becomes ``~``.

    Raises :class:`JsonPointerError` when ``~`` is not followed by ``0`` or ``1``.
    """
    if _BAD_ESCAPE.search(token):
        raise JsonPointerError(f"invalid escape in reference token {token!r}")
    # "~1" must be decoded first so that "~01" yields "~1" rather than "/".
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens.

    The empty string addresses the whole document and yields ``[]``.  Any other
    pointer must start with ``/``; otherwise, or when ``pointer`` is not a
    string, :class:`JsonPointerError` is raised.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(token) for token in pointer[1:].split("/")]


def _index(token: str, length: int, *, insert: bool = False) -> int:
    """Return the array index named by ``token`` for an array of ``length``.

    With ``insert`` the position one past the end is valid, also written ``-``.
    """
    if insert and token == "-":
        return length
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    limit = length if insert else length - 1
    # Compare digit counts first: int() refuses extremely long strings.
    if len(token) > len(str(length)) or int(token) > limit:
        raise JsonPointerError(f"array index {token} is out of range for length {length}")
    return int(token)


def _key(container: object, token: str) -> str | int:
    """Return the key or index of the existing child ``token`` of ``container``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} does not exist")
        return token
    if isinstance(container, list):
        return _index(token, len(container))
    raise JsonPointerError(f"cannot traverse {type(container).__name__} with token {token!r}")


def _walk(document: object, tokens: list[str]) -> object:
    for token in tokens:
        document = document[_key(document, token)]
    return document


def resolve_pointer(document: object, pointer: str) -> object:
    """Return the value that ``pointer`` addresses in ``document``.

    The value itself is returned, not a copy, and ``document`` is not modified.
    Raises :class:`JsonPointerError` when the pointer is malformed, names a
    missing member, uses an invalid or out-of-range array index (including
    ``-``) or descends into a scalar.
    """
    return _walk(document, parse_pointer(pointer))


def _clone(value: object) -> object:
    """Deep copy ``value``, giving every occurrence of a container its own copy.

    Unlike :func:`copy.deepcopy`, containers shared within the input do not stay
    shared, so changing one location never changes another.
    """
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _json_equal(left: object, right: object) -> bool:
    """Compare two values by JSON type and value (``true`` is not ``1``)."""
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


def _add(document: object, tokens: list[str], value: object) -> object:
    """Add ``value`` at ``tokens`` and return the (possibly new) document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_index(token, len(parent), insert=True), value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to {type(parent).__name__}")
    return document


def _remove(document: object, tokens: list[str]) -> object:
    """Remove the value at ``tokens`` from ``document`` and return that value."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _walk(document, tokens[:-1])
    return parent.pop(_key(parent, tokens[-1]))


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
    path = _member(operation, "path")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, _clone(_member(operation, "value")))
    if op == "remove":
        _remove(document, tokens)
        return document
    if op == "replace":
        value = _clone(_member(operation, "value"))
        if not tokens:
            return value
        parent = _walk(document, tokens[:-1])
        parent[_key(parent, tokens[-1])] = value
        return document
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(_walk(document, tokens), expected):
            raise JsonPatchTestError(f"test failed at {path!r}")
        return document

    source = parse_pointer(_member(operation, "from"))
    value = _walk(document, source)
    if op == "copy":
        return _add(document, tokens, _clone(value))
    if source == tokens:
        return document
    if tokens[: len(source)] == source:
        raise JsonPatchError(f"cannot move {operation['from']!r} into its own descendant {path!r}")
    _remove(document, source)
    return _add(document, tokens, value)


def apply_patch(document: object, patch: list) -> object:
    """Apply the JSON Patch ``patch`` to ``document`` atomically.

    Args:
        document: The JSON value to patch.  It is never modified.
        patch: A list of operation objects, applied in order.  Each needs
            ``op`` (``add``, ``remove``, ``replace``, ``move``, ``copy`` or
            ``test``) and ``path``; ``add``, ``replace`` and ``test`` need
            ``value``; ``move`` and ``copy`` need ``from``.

    Returns:
        A new patched document that shares no containers with ``document`` or
        ``patch``.

    Raises:
        JsonPatchError: The patch is not a list, an operation is malformed or
            cannot be applied.  Messages for a failed operation start with its
            0-based position.
        JsonPointerError: A pointer is malformed or does not resolve.
        JsonPatchTestError: A ``test`` operation does not match.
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
