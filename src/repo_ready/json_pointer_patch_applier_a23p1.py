"""Apply RFC 6902 JSON Patch operations without mutating the input.

The supported operations are ``add``, ``remove``, ``replace`` and ``test``;
``move`` and ``copy`` are rejected as unsupported.  Paths are RFC 6901 JSON
Pointers: ``""`` addresses the whole document, any other pointer starts with
``/``, and within a reference token ``~1`` means ``/`` and ``~0`` means ``~``.
A ``~`` not followed by ``0`` or ``1`` is invalid.

Operations are applied in order to a private copy of the document, so a
failing patch has no visible effect and the result never shares a dict or
list with the document or the operations.  Members of an operation that the
operation does not use are ignored.  Removing the whole document is rejected
because no JSON value would remain.

``test`` compares JSON values: booleans never equal numbers, numbers compare
numerically (``1`` equals ``1.0``), arrays compare in order and objects
compare by member regardless of order.

Only the Python standard library is used; results are fully deterministic.
"""

import copy
import re

__all__ = ["PatchError", "PatchTestError", "apply_patch", "parse_pointer"]

_OPERATIONS = ("add", "remove", "replace", "test")
_VALUE_OPERATIONS = frozenset({"add", "replace", "test"})
_BAD_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")


class PatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


class PatchTestError(PatchError):
    """Raised when a ``test`` operation finds a different value."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    Args:
        pointer: The pointer text; ``""`` yields an empty list.

    Returns:
        The reference tokens in order.

    Raises:
        TypeError: ``pointer`` is not a string.
        PatchError: ``pointer`` is non-empty without a leading ``/`` or
            contains an invalid ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise TypeError(f"pointer must be a str, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise PatchError(f"pointer must be empty or start with '/': {pointer!r}")
    if _BAD_ESCAPE.search(pointer):
        raise PatchError(f"invalid '~' escape in pointer: {pointer!r}")
    # "~1" must be decoded first so that "~01" becomes "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def _clone(value: object) -> object:
    """Deep copy ``value``, giving every dict and list occurrence its own copy."""
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _json_equal(left: object, right: object) -> bool:
    """Return whether two values are equal as JSON values."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)):
        return isinstance(right, (int, float)) and left == right
    if isinstance(left, str):
        return isinstance(right, str) and left == right
    if isinstance(left, list):
        return (
            isinstance(right, list)
            and len(left) == len(right)
            and all(map(_json_equal, left, right))
        )
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_json_equal(item, right[key]) for key, item in left.items())
        )
    return left is None and right is None


def _array_index(token: str, limit: int) -> int:
    """Convert ``token`` to an array index no greater than ``limit``."""
    if not _ARRAY_INDEX.fullmatch(token):
        raise PatchError(f"invalid array index {token!r}")
    # The length check avoids converting absurdly long digit strings.
    if len(token) > len(str(max(limit, 0))) or int(token) > limit:
        raise PatchError(f"array index {token} is out of range")
    return int(token)


def _child_key(container: object, token: str) -> str | int:
    """Return the key or index of the existing child named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise PatchError(f"member {token!r} does not exist")
        return token
    if isinstance(container, list):
        return _array_index(token, len(container) - 1)
    raise PatchError(f"cannot look up {token!r} in a {type(container).__name__}")


def _apply_one(document: object, name: str, tokens: list[str], value: object) -> object:
    """Apply one validated operation to ``document`` and return the new root."""
    if not tokens:
        if name == "remove":
            raise PatchError("cannot remove the whole document")
        if name == "test":
            if not _json_equal(document, value):
                raise PatchTestError("test failed: values differ")
            return document
        return _clone(value)

    parent = document
    for token in tokens[:-1]:
        parent = parent[_child_key(parent, token)]
    token = tokens[-1]

    if name == "add":
        if isinstance(parent, dict):
            parent[token] = _clone(value)
        elif isinstance(parent, list):
            index = len(parent) if token == "-" else _array_index(token, len(parent))
            parent.insert(index, _clone(value))
        else:
            raise PatchError(f"cannot add {token!r} to a {type(parent).__name__}")
        return document

    key = _child_key(parent, token)
    if name == "remove":
        del parent[key]
    elif name == "replace":
        parent[key] = _clone(value)
    elif not _json_equal(parent[key], value):
        raise PatchTestError("test failed: values differ")
    return document


def apply_patch(document: object, operations: list[dict] | tuple[dict, ...]) -> object:
    """Return a new document with ``operations`` applied to ``document``.

    Args:
        document: Any JSON value (dict, list, str, int, float, bool or None).
            It is never modified.
        operations: A list or tuple of operation dicts, each with ``op`` and
            ``path`` and, for ``add``, ``replace`` and ``test``, ``value``.

    Returns:
        The patched copy of ``document``.

    Raises:
        TypeError: ``operations`` is not a list or tuple, an operation is not
            a dict, or ``op`` or ``path`` is not a string.
        PatchTestError: A ``test`` operation does not match.
        PatchError: An operation is missing a member, names an unsupported
            ``op``, has a malformed pointer or cannot be applied.  Messages
            of this and ``PatchTestError`` start with ``operation N:``, where
            ``N`` is the 0-based position of the failing operation.
    """
    if not isinstance(operations, (list, tuple)):
        raise TypeError(f"operations must be a list or tuple, got {type(operations).__name__}")

    result = _clone(document)
    for position, operation in enumerate(operations):
        prefix = f"operation {position}:"
        if not isinstance(operation, dict):
            raise TypeError(f"{prefix} must be a dict, got {type(operation).__name__}")
        for member in ("op", "path"):
            if member not in operation:
                raise PatchError(f"{prefix} missing {member!r}")
            if not isinstance(operation[member], str):
                kind = type(operation[member]).__name__
                raise TypeError(f"{prefix} {member!r} must be a str, got {kind}")
        name = operation["op"]
        if name not in _OPERATIONS:
            raise PatchError(f"{prefix} unsupported op {name!r}")
        if name in _VALUE_OPERATIONS and "value" not in operation:
            raise PatchError(f"{prefix} missing 'value'")
        try:
            tokens = parse_pointer(operation["path"])
            result = _apply_one(result, name, tokens, operation.get("value"))
        except PatchError as exc:
            raise type(exc)(f"{prefix} {exc}") from exc
    return result
