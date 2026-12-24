"""Apply RFC 6902 JSON Patch documents using RFC 6901 JSON Pointers.

Documents are the Python form of JSON: dicts with string keys, lists, strings,
numbers, booleans and ``None``.  :func:`apply_patch` works on a private copy of
the document and returns it only when every operation succeeds, so a failing
patch is rolled back atomically and the caller's document and patch are never
mutated.

Rules that the RFCs leave to the implementation:

* Removing the whole document (``remove`` with path ``""``) is an error.
* Members of an operation object that the operation does not use are ignored.
* A ``move`` whose ``from`` equals its ``path`` changes nothing, but the
  location must exist.

Only the Python standard library is used; results are fully deterministic.
"""

import copy
import re

__all__ = [
    "JsonPatchError",
    "JsonPatchTestFailed",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
    "unescape_token",
]

_BAD_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is invalid or does not resolve."""


class JsonPatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match."""


def unescape_token(token: str) -> str:
    """Decode one reference token: ``~1`` becomes ``/`` and ``~0`` becomes ``~``.

    Raises :class:`JsonPointerError` if ``~`` is not followed by ``0`` or ``1``.
    """
    if _BAD_ESCAPE.search(token):
        raise JsonPointerError(f"invalid escape in pointer token {token!r}")
    # "~1" must be decoded first so that "~01" yields "~1" rather than "/".
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens.

    The empty pointer refers to the whole document and yields ``[]``.  Raises
    :class:`JsonPointerError` if ``pointer`` is not a string, is non-empty
    without a leading ``/``, or contains an invalid escape.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(token) for token in pointer[1:].split("/")]


def _array_index(token: str, length: int, *, insert: bool = False) -> int:
    """Return the list index named by ``token`` in a list of ``length`` items.

    With ``insert`` true, ``-`` and ``length`` are accepted as the append
    position.
    """
    if token == "-":
        if insert:
            return length
        raise JsonPointerError("'-' refers to a nonexistent array element")
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    limit = length if insert else length - 1
    # Comparing digit counts first avoids converting enormous integers.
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
    raise JsonPointerError(f"cannot look up {token!r} in a {type(container).__name__}")


def _walk(document: object, tokens: list[str]) -> object:
    """Return the value found by following ``tokens`` from ``document``."""
    for token in tokens:
        document = document[_child_key(document, token)]
    return document


def resolve_pointer(document: object, pointer: str) -> object:
    """Return the value that ``pointer`` refers to inside ``document``.

    The document is not modified.  The returned value is the object held by the
    document, not a copy.  Raises :class:`JsonPointerError` if the pointer is
    invalid or the location does not exist.
    """
    return _walk(document, parse_pointer(pointer))


def _clone(value: object) -> object:
    """Deep copy ``value``, giving every dict and list position its own copy.

    Unlike :func:`copy.deepcopy`, containers referenced twice do not stay
    shared, so patching one location never changes another.
    """
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _json_equal(left: object, right: object) -> bool:
    """Compare two values with JSON semantics (``true`` is not ``1``)."""
    if isinstance(left, dict) or isinstance(right, dict):
        return (
            isinstance(left, dict)
            and isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_json_equal(value, right[key]) for key, value in left.items())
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


def _add(document: object, tokens: list[str], value: object) -> object:
    """Add ``value`` at ``tokens`` and return the resulting document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(token, len(parent), insert=True), value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to a {type(parent).__name__}")
    return document


def _remove(document: object, tokens: list[str]) -> object:
    """Remove the value at ``tokens`` from ``document`` and return that value."""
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


def _member(operation: dict, name: str) -> object:
    if name not in operation:
        raise JsonPatchError(f"missing {name!r} member")
    return operation[name]


def _apply_operation(document: object, operation: object) -> object:
    """Apply one operation to ``document`` (in place) and return the result."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    name = _member(operation, "op")
    if name not in _OPERATIONS:
        raise JsonPatchError(f"unknown op {name!r}")
    path = _member(operation, "path")
    tokens = parse_pointer(path)

    if name == "remove":
        _remove(document, tokens)
        return document
    if name == "add":
        return _add(document, tokens, _clone(_member(operation, "value")))
    if name == "replace":
        return _replace(document, tokens, _clone(_member(operation, "value")))
    if name == "test":
        expected = _member(operation, "value")
        if not _json_equal(_walk(document, tokens), expected):
            raise JsonPatchTestFailed(f"test failed at {path!r}")
        return document

    source = parse_pointer(_member(operation, "from"))
    if name == "copy":
        return _add(document, tokens, _clone(_walk(document, source)))
    if len(source) < len(tokens) and tokens[: len(source)] == source:
        raise JsonPatchError("cannot move a location into its own descendant")
    if source == tokens:
        _walk(document, source)
        return document
    value = _remove(document, source)
    return _add(document, tokens, value)


def apply_patch(document: object, patch: list) -> object:
    """Return a new document with every operation of ``patch`` applied in order.

    Args:
        document: The JSON value to patch.  It is never modified.
        patch: A list of RFC 6902 operation objects.  It is never modified.

    Returns:
        The patched document, sharing no dicts or lists with the arguments.

    Raises:
        JsonPatchTestFailed: A ``test`` operation did not match.
        JsonPointerError: A pointer is invalid, an array index is invalid or
            out of range, or a location or parent does not exist.
        JsonPatchError: Base class of the above; also raised for a malformed
            patch or operation, removal of the whole document, and a ``move``
            into the source's own descendant.

        Errors from an operation start with its 0-based position in ``patch``.
        No partially patched document is ever returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = _clone(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result
