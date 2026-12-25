"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a sequence of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON-like document built
from dicts, lists and scalars.  Application is atomic: operations run against
a deep copy, so the caller's document is never mutated, and when any
operation fails a :class:`JsonPatchError` is raised and none of the earlier
operations take effect.

JSON Pointers must be empty (the whole document) or start with ``/``.
Reference tokens are unescaped with ``~1`` -> ``/`` then ``~0`` -> ``~``; any
other ``~`` sequence is rejected.  Array indices must be ``0`` or a decimal
number without leading zeros; ``-`` (one past the last element) is only
accepted as the target of ``add``.

The ``test`` operation compares values the way JSON does: numbers compare by
value (``1 == 1.0``) but booleans are never equal to numbers, and object key
order is irrelevant.

Only the Python standard library is used.
"""

import copy
import re

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_REQUIRED_MEMBERS = {
    "add": ("value",),
    "remove": (),
    "replace": ("value",),
    "move": ("from",),
    "copy": ("from",),
    "test": ("value",),
}


class JsonPatchError(ValueError):
    """Raised when a pointer is malformed or a patch operation cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for token in pointer[1:].split("/"):
        if re.search(r"~(?![01])", token):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(token.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(container: list, token: str, pointer: str, *, allow_end: bool) -> int:
    """Return the list index named by ``token``, validating its bounds."""
    if token == "-" and allow_end:
        return len(container)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def _child(node, token: str, pointer: str):
    """Return the member of ``node`` named by ``token``."""
    if isinstance(node, dict):
        if token not in node:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        return node[token]
    if isinstance(node, list):
        return node[_array_index(node, token, pointer, allow_end=False)]
    raise JsonPatchError(f"path {pointer!r} traverses a scalar value")


def _walk(document, tokens: list[str], pointer: str):
    value = document
    for token in tokens:
        value = _child(value, token, pointer)
    return value


def resolve_pointer(document, pointer: str):
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    return _walk(document, parse_pointer(pointer), pointer)


def _parent(document, tokens: list[str], pointer: str):
    """Return the container holding the target of ``tokens``."""
    parent = _walk(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of path {pointer!r} is not an object or array")
    return parent


def _add(document, tokens: list[str], pointer: str, value):
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_array_index(parent, tokens[-1], pointer, allow_end=True), value)
    return document


def _remove(document, tokens: list[str], pointer: str):
    """Remove the target of ``tokens`` and return it."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        return parent.pop(tokens[-1])
    return parent.pop(_array_index(parent, tokens[-1], pointer, allow_end=False))


def _replace(document, tokens: list[str], pointer: str, value):
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        parent[tokens[-1]] = value
    else:
        parent[_array_index(parent, tokens[-1], pointer, allow_end=False)] = value
    return document


def _json_equal(left, right) -> bool:
    """Compare two JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _validate_operation(position: int, operation) -> str:
    """Check an operation object's shape and return its ``op`` name."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {position} must be an object")
    name = operation.get("op")
    if not isinstance(name, str) or name not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"operation {position} has unknown op {name!r}")
    for member in ("path",) + _REQUIRED_MEMBERS[name]:
        if member not in operation:
            raise JsonPatchError(f"operation {position} ({name}) is missing {member!r}")
    return name


def _apply_operation(document, name: str, operation: dict):
    pointer = operation["path"]
    tokens = parse_pointer(pointer)
    if name == "add":
        return _add(document, tokens, pointer, copy.deepcopy(operation["value"]))
    if name == "remove":
        _remove(document, tokens, pointer)
        return document
    if name == "replace":
        return _replace(document, tokens, pointer, copy.deepcopy(operation["value"]))
    if name == "test":
        if not _json_equal(_walk(document, tokens, pointer), operation["value"]):
            raise JsonPatchError(f"test failed at path {pointer!r}")
        return document

    source = operation["from"]
    source_tokens = parse_pointer(source)
    if name == "copy":
        value = copy.deepcopy(_walk(document, source_tokens, source))
        return _add(document, tokens, pointer, value)
    # move
    if tokens == source_tokens:
        _walk(document, source_tokens, source)
        return document
    if tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {pointer!r}")
    value = _remove(document, source_tokens, source)
    return _add(document, tokens, pointer, value)


def apply_patch(document, patch: list):
    """Apply the RFC 6902 ``patch`` to ``document`` and return the result.

    Args:
        document: JSON-like value (dicts, lists, strings, numbers, booleans
            and ``None``).  It is never mutated.
        patch: List of operation objects, each with an ``op`` and ``path``
            plus ``value`` (``add``, ``replace``, ``test``) or ``from``
            (``move``, ``copy``).

    Returns:
        A new document with every operation applied in order.

    Raises:
        JsonPatchError: If the patch is malformed, a pointer is invalid, a
            target or parent is missing, an array index is out of range, a
            ``test`` fails, or a ``move`` targets its own descendant.  No
            partial result is ever produced.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        name = _validate_operation(position, operation)
        result = _apply_operation(result, name, operation)
    return result
