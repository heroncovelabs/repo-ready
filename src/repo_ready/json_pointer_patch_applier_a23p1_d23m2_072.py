"""Apply RFC 6902 JSON Patch operations without mutating the input document.

Supported operations are ``add``, ``remove``, ``replace`` and ``test``; paths
are RFC 6901 JSON Pointers (``~1`` decodes to ``/`` and ``~0`` to ``~``).
``move`` and ``copy`` are not supported and are rejected like any other
unknown operation.

Documents and operation values must be JSON data: ``dict`` with ``str`` keys,
``list``, ``str``, ``int``, finite ``float``, ``bool`` and ``None``.  A patch
is all or nothing: the first failing operation raises and no partial result is
returned.  The result shares no containers with the document or the patch.

Removing the whole document (``remove`` with path ``""``) is rejected because
there would be no JSON value left to return.

Only the Python standard library is used; results are fully deterministic.
"""

import math
import re

__all__ = [
    "JsonPatchError",
    "JsonPatchTestFailed",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
]

_OPERATIONS = ("add", "remove", "replace", "test")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """A patch, document or operation is invalid or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """A JSON Pointer is malformed or does not resolve."""


class JsonPatchTestFailed(JsonPatchError):
    """A ``test`` operation found a different value."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    ``""`` (the whole document) yields ``[]``.  Any other pointer must start
    with ``/``, and every ``~`` must be followed by ``0`` or ``1``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    if _BAD_ESCAPE.search(pointer):
        raise JsonPointerError(f"invalid '~' escape in pointer: {pointer!r}")
    # "~1" must be decoded before "~0" so that "~01" becomes "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def apply_patch(document: object, patch: list) -> object:
    """Return a new document with the operations in ``patch`` applied in order.

    Args:
        document: Any JSON value.  It is never modified.
        patch: A list of operation dicts, each with ``op``, ``path`` and, for
            ``add``, ``replace`` and ``test``, ``value``.  Other members are
            ignored, as RFC 6902 requires.

    Raises:
        JsonPointerError: A path is malformed or does not resolve.
        JsonPatchTestFailed: A ``test`` operation did not match.
        JsonPatchError: Any other invalid patch or non-JSON data.  It is the
            base class of the two errors above.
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


def _apply_operation(document: object, operation: object) -> object:
    """Apply one operation to ``document``, which this module owns."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    name = operation.get("op")
    if name not in _OPERATIONS:
        raise JsonPatchError(f"unsupported op: {name!r}")
    if "path" not in operation:
        raise JsonPatchError(f"{name} requires 'path'")
    if name != "remove" and "value" not in operation:
        raise JsonPatchError(f"{name} requires 'value'")
    tokens = parse_pointer(operation["path"])
    value = _clone(operation["value"]) if name != "remove" else None

    if not tokens:
        if name == "remove":
            raise JsonPatchError("cannot remove the whole document")
        if name == "test":
            _check_equal(document, value, "")
            return document
        return value

    parent = document
    for token in tokens[:-1]:
        parent = parent[_existing_key(parent, token)]
    last = tokens[-1]

    if name == "add":
        if isinstance(parent, dict):
            parent[last] = value
        elif isinstance(parent, list):
            index = len(parent) if last == "-" else _array_index(last, len(parent))
            parent.insert(index, value)
        else:
            raise JsonPointerError(f"cannot add {last!r} to a non-container value")
        return document

    key = _existing_key(parent, last)
    if name == "remove":
        del parent[key]
    elif name == "replace":
        parent[key] = value
    else:
        _check_equal(parent[key], value, operation["path"])
    return document


def _existing_key(container: object, token: str) -> str | int:
    """Return the key or index in ``container`` that ``token`` refers to."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member not found: {token!r}")
        return token
    if isinstance(container, list):
        return _array_index(token, len(container) - 1)
    raise JsonPointerError(f"cannot resolve {token!r} in a non-container value")


def _array_index(token: str, highest: int) -> int:
    """Parse ``token`` as an array index no greater than ``highest``."""
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index: {token!r}")
    # Compare lengths first: int() refuses extremely long digit strings.
    if len(token) > len(str(highest)) or int(token) > highest:
        raise JsonPointerError(f"array index out of range: {token}")
    return int(token)


def _clone(value: object) -> object:
    """Deep-copy a JSON value, rejecting anything JSON cannot represent.

    Unlike :func:`copy.deepcopy` this never preserves aliasing, so patching one
    location cannot change another that happened to hold the same object.
    """
    if value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"non-finite number: {value}")
        return value
    if isinstance(value, list):
        return [_clone(item) for item in value]
    if isinstance(value, dict):
        for key in value:
            if not isinstance(key, str):
                raise JsonPatchError(f"object keys must be strings, got {type(key).__name__}")
        return {key: _clone(item) for key, item in value.items()}
    raise JsonPatchError(f"not a JSON value: {type(value).__name__}")


def _json_equal(left: object, right: object) -> bool:
    """Compare as RFC 6902 section 4.6 does: ``1 == 1.0`` but ``1 != true``."""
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


def _check_equal(actual: object, expected: object, path: str) -> None:
    if not _json_equal(actual, expected):
        raise JsonPatchTestFailed(f"test failed at {path!r}")
