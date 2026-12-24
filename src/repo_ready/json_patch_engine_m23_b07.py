"""Apply RFC 6902 JSON Patch documents atomically, using RFC 6901 pointers.

Documents are built from dicts (objects), lists (arrays) and scalar values.
:func:`apply_patch` works on a private copy of the document and returns it only
when every operation succeeds.  On any failure an exception is raised and the
partially patched copy is discarded, so the caller's document and patch are
never mutated.

Every failure caused by a bad pointer or patch raises :class:`JsonPatchError`
or one of its subclasses: :class:`JsonPointerError` for a pointer that is
malformed or cannot be resolved, and :class:`JsonPatchTestError` for a ``test``
operation whose value does not match.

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

_BAD_ESCAPE = re.compile(r"~(?![01])")
# RFC 6901: "0", or ASCII digits without a leading zero.
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or cannot be resolved."""


class JsonPatchTestError(JsonPatchError):
    """Raised when a ``test`` operation does not match."""


def unescape_token(token: str) -> str:
    """Decode one reference token: ``~1`` becomes ``/`` and ``~0`` becomes ``~``.

    Raises :class:`JsonPointerError` for a ``~`` not followed by ``0`` or ``1``.
    """
    if _BAD_ESCAPE.search(token):
        raise JsonPointerError(f"invalid escape in pointer token {token!r}")
    # "~1" must be decoded first so that "~01" yields "~1" rather than "/".
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into its unescaped reference tokens.

    The empty pointer refers to the whole document and yields ``[]``.  Raises
    :class:`JsonPointerError` when ``pointer`` is not a string, is non-empty
    without a leading ``/`` or contains an invalid escape.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(token) for token in pointer[1:].split("/")]


def _clone(value: object) -> object:
    """Deep-copy ``value`` so that no two places in the result share a container."""
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _array_index(array: list, token: str, *, insert: bool = False) -> int:
    """Return the index named by ``token``.

    With ``insert`` the position one past the end is allowed, written either as
    the array length or as ``-``.
    """
    if insert and token == "-":
        return len(array)
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    limit = len(array) if insert else len(array) - 1
    # Comparing lengths first avoids converting arbitrarily long digit strings.
    if len(token) > len(str(len(array))) or int(token) > limit:
        raise JsonPointerError(f"array index {token} is out of range")
    return int(token)


def _child_key(container: object, token: str) -> str | int:
    """Return the key or index of the existing child ``token`` of ``container``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} does not exist")
        return token
    if isinstance(container, list):
        return _array_index(container, token)
    raise JsonPointerError(f"cannot traverse {type(container).__name__} with token {token!r}")


def _walk(document: object, tokens: list[str]) -> object:
    """Return the value that ``tokens`` refer to inside ``document``."""
    for token in tokens:
        document = document[_child_key(document, token)]
    return document


def resolve_pointer(document: object, pointer: str) -> object:
    """Return a copy of the value that ``pointer`` refers to in ``document``.

    Raises :class:`JsonPointerError` when the pointer is malformed or does not
    refer to an existing value.
    """
    return _clone(_walk(document, parse_pointer(pointer)))


def _add(document: object, tokens: list[str], value: object) -> object:
    """Add ``value`` at ``tokens`` and return the resulting document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, token, insert=True), value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to {type(parent).__name__}")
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


def _json_equal(left: object, right: object) -> bool:
    """Compare two values as JSON: booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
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
    return left == right


def _member(operation: dict, name: str) -> object:
    if name not in operation:
        raise JsonPatchError(f"missing {name!r} member")
    return operation[name]


def _apply_operation(document: object, operation: object) -> object:
    """Apply one operation to ``document`` and return the resulting document."""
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
    if name in ("move", "copy"):
        source = parse_pointer(_member(operation, "from"))
        value = _walk(document, source)
        if name == "copy":
            return _add(document, tokens, _clone(value))
        if source == tokens:
            return document
        if tokens[: len(source)] == source:
            raise JsonPatchError(f"cannot move a value into its own descendant {path!r}")
        _remove(document, source)
        return _add(document, tokens, value)

    value = _member(operation, "value")
    if name == "add":
        return _add(document, tokens, _clone(value))
    if name == "replace":
        return _replace(document, tokens, _clone(value))
    if not _json_equal(_walk(document, tokens), value):
        raise JsonPatchTestError(f"test failed at {path!r}")
    return document


def apply_patch(document: object, patch: list) -> object:
    """Apply an RFC 6902 patch to ``document`` and return the patched copy.

    Args:
        document: The JSON document to patch.  It is never mutated.
        patch: A list of operation objects, applied in order.  Members that an
            operation does not define are ignored.

    Returns:
        A new document with every operation applied.

    Raises:
        JsonPatchError: ``patch`` is not a list, or an operation is malformed
            or cannot be applied.  The message names the 0-based operation.
        JsonPointerError: A ``path`` or ``from`` pointer is malformed, has an
            invalid array index or refers to a missing value or parent.
        JsonPatchTestError: A ``test`` operation does not match.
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
