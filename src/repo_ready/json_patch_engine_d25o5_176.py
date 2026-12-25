"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` never mutates its inputs.  The patch is applied to a deep
copy of the document, operation by operation; if any operation fails the copy
is discarded and a :class:`JsonPatchError` is raised, so the caller never sees
a partially patched document (atomic rollback).  On success the patched copy
is returned.

Pointers
--------
A JSON Pointer is either the empty string (the whole document) or a sequence
of ``/``-prefixed reference tokens.  ``~1`` unescapes to ``/`` and ``~0`` to
``~``; any other ``~`` sequence is rejected.  Tokens that address array
elements must be ``0`` or a decimal number without leading zeros.  The token
``-`` addresses the position after the last element and is only valid for
``add``.

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` behave as
defined by RFC 6902.  Additionally, a ``move`` whose ``from`` location is a
proper prefix of ``path`` (moving a value into its own descendant) is
rejected, and a ``remove`` of the whole document is rejected.

Only the Python standard library is used; results are fully deterministic.
"""

import copy
import re

__all__ = ["JsonPatchError", "apply_patch", "escape_token", "parse_pointer", "unescape_token"]

OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised for a malformed pointer, a malformed patch or a failed operation."""


def unescape_token(token: str) -> str:
    """Decode one RFC 6901 reference token (``~1`` -> ``/``, ``~0`` -> ``~``)."""
    if not isinstance(token, str):
        raise TypeError(f"token must be a str, got {type(token).__name__}")
    if _BAD_ESCAPE_RE.search(token):
        raise JsonPatchError(f"invalid escape sequence in pointer token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def escape_token(token: str) -> str:
    """Encode one member name as an RFC 6901 reference token."""
    if not isinstance(token, str):
        raise TypeError(f"token must be a str, got {type(token).__name__}")
    return token.replace("~", "~0").replace("/", "~1")


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of a JSON Pointer.

    ``""`` yields ``[]`` (the whole document).  Any other pointer must start
    with ``/``; raises :class:`JsonPatchError` otherwise.
    """
    if not isinstance(pointer, str):
        raise TypeError(f"pointer must be a str, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(raw) for raw in pointer[1:].split("/")]


def _array_index(token: str, length: int, allow_end: bool) -> int:
    """Validate ``token`` as an index into an array of ``length`` elements."""
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length + 1 if allow_end else length
    if index >= limit:
        raise JsonPatchError(f"array index {index} out of range for length {length}")
    return index


def _child(container, token: str):
    """Return the member or element of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), allow_end=False)]
    raise JsonPatchError(f"cannot traverse into a scalar at {token!r}")


def _get(root, tokens: list[str]):
    current = root
    for token in tokens:
        current = _child(current, token)
    return current


def _parent(root, tokens: list[str]):
    """Return the container holding the location named by ``tokens``."""
    parent = _get(root, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError("parent location is not a container")
    return parent


def _add(root, tokens: list[str], value):
    if not tokens:
        return value
    parent = _parent(root, tokens)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif key == "-":
        parent.append(value)
    else:
        parent.insert(_array_index(key, len(parent), allow_end=True), value)
    return root


def _remove(root, tokens: list[str]):
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _parent(root, tokens)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        del parent[key]
    else:
        if key == "-":
            raise JsonPatchError("'-' does not name an existing array element")
        del parent[_array_index(key, len(parent), allow_end=False)]
    return root


def _replace(root, tokens: list[str], value):
    if not tokens:
        return value
    parent = _parent(root, tokens)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        parent[key] = value
    else:
        if key == "-":
            raise JsonPatchError("'-' does not name an existing array element")
        parent[_array_index(key, len(parent), allow_end=False)] = value
    return root


def _equal(left, right) -> bool:
    """JSON equality: booleans never equal numbers, numbers compare by value."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equal(left[k], right[k]) for k in left)
    return False


def _require_pointer(op: dict, field: str) -> list[str]:
    if field not in op:
        raise JsonPatchError(f"operation is missing {field!r}")
    if not isinstance(op[field], str):
        raise JsonPatchError(f"{field!r} must be a string")
    return parse_pointer(op[field])


def _apply_one(root, op):
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = op.get("op")
    if name not in OPERATIONS:
        raise JsonPatchError(f"unknown operation {name!r}")
    path = _require_pointer(op, "path")

    if name in ("add", "replace", "test"):
        if "value" not in op:
            raise JsonPatchError(f"{name} operation is missing 'value'")
        value = copy.deepcopy(op["value"])

    if name == "add":
        return _add(root, path, value)
    if name == "remove":
        return _remove(root, path)
    if name == "replace":
        return _replace(root, path, value)
    if name == "test":
        if not _equal(_get(root, path), value):
            raise JsonPatchError(f"test failed at {op['path']!r}")
        return root

    source = _require_pointer(op, "from")
    if name == "copy":
        return _add(root, path, copy.deepcopy(_get(root, source)))

    # move
    if source == path:
        _get(root, source)
        return root
    if len(path) > len(source) and path[: len(source)] == source:
        raise JsonPatchError("cannot move a value into one of its own children")
    moved = _get(root, source)
    root = _remove(root, source)
    return _add(root, path, moved)


def apply_patch(document, patch: list):
    """Apply the RFC 6902 operations in ``patch`` to a copy of ``document``.

    Args:
        document: Any JSON value.  It is deep-copied and never modified.
        patch: A list of operation objects, each with an ``op`` name and a
            ``path`` string, plus ``value`` (add, replace, test) or ``from``
            (move, copy).

    Returns:
        The patched document.  If any operation fails the whole patch is
        discarded and :class:`JsonPatchError` is raised, naming the index of
        the failing operation.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    root = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            root = _apply_one(root, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return root
