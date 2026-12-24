"""Apply RFC 6902 JSON Patch documents atomically, using RFC 6901 pointers.

Atomicity
---------
:func:`apply_patch` never mutates the document or the patch it is given.  All
operations run against a private copy, which is returned only when every one
of them succeeds.  When any operation fails, the copy is discarded and an
exception is raised, so the caller's document is exactly as it was.

Values
------
Documents and operation values must be JSON data: ``dict`` with ``str`` keys,
``list``, ``str``, ``int``, finite ``float``, ``bool`` and ``None``.  Anything
else, including tuples and circular containers, is rejected.  Every value is
copied on the way in, so no two locations of a result share a container.

Choices where the RFCs leave room
---------------------------------
* Removing the whole document (``remove`` with path ``""``) is an error,
  because the result would not be a JSON document.
* Unknown members of an operation object are ignored (RFC 6902 section 4).
* ``test`` compares numbers numerically (``1`` equals ``1.0``) but never
  treats a boolean as a number.

Only the Python standard library is used.
"""

import math
import re

__all__ = [
    "JsonPatchError",
    "JsonPatchTestFailed",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_BAD_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """A patch could not be applied.

    ``operation_index`` is the 0-based position of the failing operation, or
    ``None`` when the failure does not belong to a single operation.
    """

    operation_index: int | None = None


class JsonPointerError(JsonPatchError):
    """A JSON Pointer is malformed or does not resolve."""


class JsonPatchTestFailed(JsonPatchError):
    """A ``test`` operation found a different value."""


def parse_pointer(pointer: str) -> list[str]:
    """Validate ``pointer`` and return its unescaped reference tokens.

    The empty string refers to the whole document and yields ``[]``.  Any
    other pointer must start with ``/``, and ``~`` may only appear as ``~0``
    (for ``~``) or ``~1`` (for ``/``).
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    if _BAD_ESCAPE.search(pointer):
        raise JsonPointerError(f"pointer has an invalid '~' escape: {pointer!r}")
    # "~1" is decoded before "~0" so that "~01" becomes "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def _array_index(token: str, limit: int) -> int:
    """Return ``token`` as an array index no greater than ``limit``."""
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    # Comparing lengths first avoids converting arbitrarily long digit strings.
    if len(token) > len(str(max(limit, 0))) or int(token) > limit:
        raise JsonPointerError(f"array index {token} is out of range")
    return int(token)


def _member(container: object, token: str) -> str | int:
    """Return the key or index of the existing child ``token`` of ``container``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} does not exist")
        return token
    if isinstance(container, list):
        return _array_index(token, len(container) - 1)
    raise JsonPointerError(f"cannot look up {token!r} in a value that is not an object or array")


def _walk(document: object, tokens: list[str]) -> object:
    for token in tokens:
        document = document[_member(document, token)]
    return document


def resolve_pointer(document: object, pointer: str) -> object:
    """Return the value ``pointer`` refers to in ``document`` (not a copy).

    Raises :class:`JsonPointerError` when the pointer is malformed or the
    value does not exist.  ``-`` never resolves in an array.
    """
    return _walk(document, parse_pointer(pointer))


def _clone(value: object) -> object:
    """Return an independent copy of JSON data, rejecting anything else.

    The walk is iterative, so nesting depth is not bound by the recursion
    limit.  ``copy.deepcopy`` is not used because it preserves shared
    references, which would let one operation change two locations.
    """
    result: list = [None]
    active: set[int] = set()
    # Entries are (source, target, key); a ``None`` target marks the point
    # where all children of ``source`` have been copied.
    stack: list = [(value, result, 0)]
    while stack:
        source, target, key = stack.pop()
        if target is None:
            active.discard(id(source))
            continue
        if isinstance(source, (dict, list)):
            if id(source) in active:
                raise JsonPatchError("circular reference in JSON value")
            active.add(id(source))
            stack.append((source, None, None))
            if isinstance(source, dict):
                if not all(isinstance(name, str) for name in source):
                    raise JsonPatchError("object member names must be strings")
                # Pre-filling the keys preserves member order.
                copied = dict.fromkeys(source)
                stack.extend((child, copied, name) for name, child in source.items())
            else:
                copied = [None] * len(source)
                stack.extend((child, copied, index) for index, child in enumerate(source))
            target[key] = copied
        elif source is None or isinstance(source, (str, int)):
            target[key] = source
        elif isinstance(source, float) and math.isfinite(source):
            target[key] = source
        else:
            raise JsonPatchError(f"not a JSON value: {type(source).__name__}")
    return result[0]


def _json_equal(left: object, right: object) -> bool:
    """Compare two JSON values as RFC 6902 section 4.6 requires."""
    stack = [(left, right)]
    while stack:
        first, second = stack.pop()
        if isinstance(first, dict):
            if not isinstance(second, dict) or first.keys() != second.keys():
                return False
            stack.extend((child, second[name]) for name, child in first.items())
        elif isinstance(first, list):
            if not isinstance(second, list) or len(first) != len(second):
                return False
            stack.extend(zip(first, second))
        elif isinstance(first, bool) or isinstance(second, bool) or first is None:
            if first is not second:
                return False
        elif first != second:
            return False
    return True


def _add(document: object, tokens: list[str], value: object) -> object:
    """Insert ``value`` at ``tokens`` and return the (possibly new) root."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        index = len(parent) if token == "-" else _array_index(token, len(parent))
        parent.insert(index, value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to a value that is not an object or array")
    return document


def _remove(document: object, tokens: list[str]) -> object:
    """Delete the value at ``tokens`` and return it."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _walk(document, tokens[:-1])
    return parent.pop(_member(parent, tokens[-1]))


def _required(operation: dict, name: str) -> object:
    if name not in operation:
        raise JsonPatchError(f"missing required member {name!r}")
    return operation[name]


def _apply_operation(document: object, operation: object) -> object:
    """Apply one operation to the private ``document`` and return the root."""
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    name = _required(operation, "op")
    if name not in _OPERATIONS:
        raise JsonPatchError(f"unknown op {name!r}")
    path = _required(operation, "path")
    tokens = parse_pointer(path)

    if name == "remove":
        _remove(document, tokens)
        return document

    if name in ("move", "copy"):
        source = parse_pointer(_required(operation, "from"))
        value = _walk(document, source)
        if name == "copy":
            return _add(document, tokens, _clone(value))
        if source == tokens:
            return document
        if tokens[: len(source)] == source:
            raise JsonPatchError("cannot move a value into one of its own children")
        _remove(document, source)
        return _add(document, tokens, value)

    value = _clone(_required(operation, "value"))
    if name == "add":
        return _add(document, tokens, value)
    if name == "replace":
        if not tokens:
            return value
        parent = _walk(document, tokens[:-1])
        parent[_member(parent, tokens[-1])] = value
        return document
    if not _json_equal(_walk(document, tokens), value):
        raise JsonPatchTestFailed(f"test failed at {path!r}")
    return document


def apply_patch(document: object, patch: list) -> object:
    """Return a copy of ``document`` with every operation of ``patch`` applied.

    Args:
        document: The JSON value to patch.  It is never modified.
        patch: A list of RFC 6902 operation objects, applied in order.  It is
            never modified.

    Raises:
        JsonPointerError: A pointer is malformed or does not resolve.
        JsonPatchTestFailed: A ``test`` operation did not match.
        JsonPatchError: Base class of the above; also raised for a malformed
            patch or a value that is not JSON data.  ``operation_index`` names
            the failing operation.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = _clone(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            exc.operation_index = index
            exc.args = (f"operation {index}: {exc}",)
            raise
    return result
