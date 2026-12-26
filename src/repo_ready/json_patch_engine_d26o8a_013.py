"""Apply RFC 6902 JSON Patch documents atomically.

Locations are RFC 6901 JSON Pointers.  Only ``dict`` objects and ``list``
arrays can be traversed.  :func:`apply_patch` works on a private copy of the
document, so the caller's document and patch are never mutated: either every
operation succeeds and the patched copy is returned, or an error is raised and
all partial work is discarded.

Choices where the RFCs leave room:

* ``remove`` of the whole document (path ``""``) is rejected, because no JSON
  value would remain.
* ``-`` names the position after the last array element.  It is only valid as
  the target of ``add``, ``move`` or ``copy``.
* ``test`` compares JSON values: booleans never equal numbers, while numbers
  compare numerically (``1`` equals ``1.0``).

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
]

_BAD_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


class JsonPatchTestError(JsonPatchError):
    """Raised when a ``test`` operation does not match."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    Raises :class:`JsonPointerError` when ``pointer`` is not a string, is
    non-empty without a leading ``/``, or holds a ``~`` not followed by ``0``
    or ``1``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    if _BAD_ESCAPE.search(pointer):
        raise JsonPointerError(f"invalid '~' escape in pointer: {pointer!r}")
    # "~1" must be decoded before "~0" so that "~01" yields "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: object, pointer: str) -> object:
    """Return the value ``pointer`` refers to in ``document``.

    The value itself is returned, not a copy.  Raises
    :class:`JsonPointerError` when the pointer is invalid or does not resolve.
    """
    return _walk(document, parse_pointer(pointer))


def apply_patch(document: object, patch: list) -> object:
    """Return a copy of ``document`` with every operation of ``patch`` applied.

    Args:
        document: Any JSON value.  It is not mutated.
        patch: A list of RFC 6902 operation objects, applied in order.  Members
            an operation does not use are ignored.

    Raises:
        JsonPatchTestError: A ``test`` operation did not match.
        JsonPointerError: A pointer is malformed, has an invalid array index or
            refers to a missing location or parent.
        JsonPatchError: Any other malformed or inapplicable operation; this is
            also the base class of the two errors above.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = _clone(document)
    for number, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {number}: {exc}") from exc
    return result


def _clone(value: object) -> object:
    """Deep-copy ``value`` without preserving aliases between containers."""
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    """Convert ``token`` to an index into an array of ``length`` elements.

    With ``allow_end`` the position ``length`` (also written ``-``) is valid.
    """
    limit = length if allow_end else length - 1
    if token == "-":
        index = length
    elif _ARRAY_INDEX.fullmatch(token) is None:
        raise JsonPointerError(f"invalid array index: {token!r}")
    elif len(token) > len(str(length)):
        # Out of range; avoid int() on arbitrarily long digit strings.
        index = length + 1
    else:
        index = int(token)
    if index > limit:
        raise JsonPointerError(f"array index out of range: {token!r} (length {length})")
    return index


def _child_key(container: object, token: str) -> str | int:
    """Return the key or index of the existing child named ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member not found: {token!r}")
        return token
    if isinstance(container, list):
        return _array_index(token, len(container), allow_end=False)
    raise JsonPointerError(f"cannot traverse {type(container).__name__} with token {token!r}")


def _walk(document: object, tokens: list[str]) -> object:
    for token in tokens:
        document = document[_child_key(document, token)]
    return document


def _add(document: object, tokens: list[str], value: object) -> object:
    """Add ``value`` at ``tokens`` and return the (possibly new) document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(token, len(parent), allow_end=True), value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to {type(parent).__name__}")
    return document


def _remove(document: object, tokens: list[str]) -> object:
    """Remove the value at ``tokens`` in place and return it."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _walk(document, tokens[:-1])
    return parent.pop(_child_key(parent, tokens[-1]))


def _replace(document: object, tokens: list[str], value: object) -> object:
    """Replace the existing value at ``tokens`` and return the document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    parent[_child_key(parent, tokens[-1])] = value
    return document


def _json_equal(left: object, right: object) -> bool:
    """Compare two values with JSON type semantics."""
    if isinstance(left, dict) or isinstance(right, dict):
        return (
            isinstance(left, dict)
            and isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_json_equal(item, right[key]) for key, item in left.items())
        )
    if isinstance(left, list) or isinstance(right, list):
        return (
            isinstance(left, list)
            and isinstance(right, list)
            and len(left) == len(right)
            and all(map(_json_equal, left, right))
        )
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    return left == right


def _member(operation: dict, name: str) -> object:
    if name not in operation:
        raise JsonPatchError(f"missing member {name!r}")
    return operation[name]


def _apply_operation(document: object, operation: object) -> object:
    """Apply one operation to the private ``document`` and return the result."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = _member(operation, "op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown op: {op!r}")
    path = _member(operation, "path")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, _clone(_member(operation, "value")))
    if op == "remove":
        _remove(document, tokens)
        return document
    if op == "replace":
        return _replace(document, tokens, _clone(_member(operation, "value")))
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
        raise JsonPatchError("cannot move a value into its own descendant")
    _remove(document, source)
    return _add(document, tokens, value)
