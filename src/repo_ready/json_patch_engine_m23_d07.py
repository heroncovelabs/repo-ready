"""Apply RFC 6902 JSON Patch documents using RFC 6901 JSON Pointers.

Documents are ordinary JSON values: ``dict``, ``list``, ``str``, numbers,
``bool`` and ``None``.  Neither the document nor the patch passed in is ever
mutated.

Atomicity
---------
:func:`apply_patch` works on a private copy of the document and only returns
it once every operation has succeeded.  A failure raises and discards the
copy, so no partial result is ever visible.

Errors
------
``JsonPatchError``
    Base class (a ``ValueError``): malformed patch or operation, or an
    operation that cannot be applied.
``JsonPointerError``
    Bad pointer syntax or escape, invalid array index, or a missing target or
    parent.
``JsonPatchTestError``
    A ``test`` operation did not match.

Removing the whole document (``remove`` with path ``""``) is rejected, because
the result would not be a JSON value.

Only the Python standard library is used; results are fully deterministic.
"""

import copy
import re

__all__ = [
    "OPERATIONS",
    "JsonPatchError",
    "JsonPatchTestError",
    "JsonPointerError",
    "apply_patch",
    "escape_token",
    "parse_pointer",
    "resolve_pointer",
    "unescape_token",
]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

_BAD_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is invalid or does not resolve."""


class JsonPatchTestError(JsonPatchError):
    """Raised when a ``test`` operation does not match the document."""


def escape_token(token: str) -> str:
    """Escape one reference token (``~`` becomes ``~0``, ``/`` becomes ``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Decode one reference token.

    ``~1`` is decoded before ``~0`` so that ``~01`` yields ``~1``.  A ``~`` not
    followed by ``0`` or ``1`` raises :class:`JsonPointerError`.
    """
    if _BAD_ESCAPE.search(token):
        raise JsonPointerError(f"invalid escape in token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into decoded reference tokens (``""`` gives ``[]``)."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(token) for token in pointer[1:].split("/")]


def resolve_pointer(document, pointer: str):
    """Return a copy of the value that ``pointer`` references in ``document``.

    Raises :class:`JsonPointerError` when the pointer is invalid or the target
    does not exist (including the array token ``-``).
    """
    return _clone(_walk(document, parse_pointer(pointer)))


def apply_patch(document, patch):
    """Return a new document with every operation of ``patch`` applied in order.

    Args:
        document: The JSON value to patch.  It is not modified.
        patch: A list (or tuple) of RFC 6902 operation dicts.  Members that an
            operation does not define are ignored.

    Returns:
        The patched copy of ``document``.

    Raises:
        JsonPatchError: The patch or an operation is malformed or cannot be
            applied.  :class:`JsonPointerError` and :class:`JsonPatchTestError`
            are subclasses.  Messages from a failing operation start with its
            0-based position, ``operation N:``.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = _clone(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result


def _clone(value):
    """Copy a JSON value so that no two containers in the copy are shared."""
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _array_index(token: str, limit: int) -> int:
    """Parse ``token`` as a canonical array index in ``range(limit)``."""
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    # Compare lengths first: int() refuses extremely long digit strings.
    if len(token) > len(str(limit)) or int(token) >= limit:
        raise JsonPointerError(f"array index {token} is out of range")
    return int(token)


def _child_key(container, token: str):
    """Return the key or index of an existing child of ``container``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} does not exist")
        return token
    if isinstance(container, list):
        return _array_index(token, len(container))
    raise JsonPointerError(f"cannot look up {token!r} in a {type(container).__name__}")


def _walk(document, tokens: list[str]):
    """Return the value referenced by ``tokens`` (not a copy)."""
    for token in tokens:
        document = document[_child_key(document, token)]
    return document


def _add(document, tokens: list[str], value):
    """Add ``value`` at ``tokens`` and return the (possibly new) document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        # Insertion may target one past the last element.
        index = len(parent) if token == "-" else _array_index(token, len(parent) + 1)
        parent.insert(index, value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to a {type(parent).__name__}")
    return document


def _remove(document, tokens: list[str]):
    """Remove the existing value at ``tokens`` in place and return it."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _walk(document, tokens[:-1])
    return parent.pop(_child_key(parent, tokens[-1]))


def _replace(document, tokens: list[str], value):
    """Replace the existing value at ``tokens`` and return the document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    parent[_child_key(parent, tokens[-1])] = value
    return document


def _json_equal(left, right) -> bool:
    """Compare by JSON type and value, so ``True`` differs from ``1``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(item, right[key]) for key, item in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _member(operation: dict, name: str):
    if name not in operation:
        raise JsonPatchError(f"missing required member {name!r}")
    return operation[name]


def _apply_operation(document, operation):
    """Apply one operation to the private ``document`` and return the result."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be a dict, got {type(operation).__name__}")
    name = _member(operation, "op")
    if name not in OPERATIONS:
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
        if tokens == source:
            return document
        if tokens[: len(source)] == source:
            raise JsonPatchError("cannot move a value into its own descendant")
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
