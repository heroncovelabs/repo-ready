"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

Public API
----------
``apply_patch(document, patch)``
    Return a new document with every operation of ``patch`` applied in
    order.  ``document`` and ``patch`` are never mutated.  The patch is
    applied to a deep copy, so when any operation fails the caller gets a
    :class:`PatchError` and no partial result: the original document is
    untouched (atomic rollback).

``parse_pointer(pointer)``
    Split an RFC 6901 pointer into its unescaped reference tokens.  ``""``
    is the whole document; any other pointer must start with ``/``.  ``~1``
    unescapes to ``/`` and ``~0`` to ``~``; any other ``~`` escape is
    rejected.

Operations
----------
Each operation is a dict with an ``op`` member and a ``path`` member:

* ``add``      needs ``value``; inserts into an object member or before an
  array index (``-`` appends to an array).
* ``remove``   deletes an existing object member or array element.
* ``replace``  needs ``value``; the target must already exist.
* ``move``     needs ``from``; removes the value at ``from`` and adds it at
  ``path``.  ``from`` may not be a proper prefix of ``path`` (a value cannot
  be moved into its own descendant).
* ``copy``     needs ``from``; like ``move`` but the source is kept.
* ``test``     needs ``value``; fails unless the target equals ``value``.
  JSON equality is used, so ``true`` does not equal ``1``.

Array indices are canonical decimal strings: ``0`` or a number without
leading zeros.  Indices outside the valid range, missing parents and missing
members all raise :class:`PatchError`.  The root document cannot be removed,
moved or copied.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = ["PatchError", "PointerError", "apply_patch", "parse_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_OPS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class PatchError(ValueError):
    """Raised for a malformed patch or an operation that cannot be applied."""


class PointerError(PatchError):
    """Raised for a malformed RFC 6901 JSON Pointer."""


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of an RFC 6901 ``pointer``.

    Raises :class:`PointerError` when ``pointer`` is not a string, does not
    start with ``/``, or contains a ``~`` that is not followed by ``0`` or
    ``1``.
    """
    if not isinstance(pointer, str):
        raise PointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw) or raw.endswith("~"):
            raise PointerError(f"invalid escape in pointer token {raw!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _index(token: str, length: int, allow_end: bool) -> int:
    """Validate an array index token against a list of ``length`` items."""
    if not _INDEX_RE.fullmatch(token):
        raise PatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise PatchError(f"array index {index} out of range for length {length}")
    return index


def _child(container: Any, token: str) -> Any:
    """Return the member or element of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise PatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, len(container), allow_end=False)]
    raise PatchError(f"cannot traverse into a {type(container).__name__} value")


def _parent_and_key(document: Any, tokens: list[str]) -> tuple[Any, str]:
    """Walk to the parent of the final token; the parent must exist."""
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token)
    return parent, tokens[-1]


def _get(document: Any, tokens: list[str]) -> Any:
    """Return the value at the reference ``tokens``."""
    value = document
    for token in tokens:
        value = _child(value, token)
    return value


def _json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values; booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    if left is None or right is None:
        return left is right
    if isinstance(left, str) or isinstance(right, str):
        return isinstance(left, str) and isinstance(right, str) and left == right
    return left == right


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    """Insert ``value`` at ``tokens`` and return the resulting document."""
    if not tokens:
        return value
    parent, key = _parent_and_key(document, tokens)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_index(key, len(parent), allow_end=True), value)
    else:
        raise PatchError(f"cannot add into a {type(parent).__name__} value")
    return document


def _remove(document: Any, tokens: list[str]) -> Any:
    """Delete the value at ``tokens`` and return the resulting document."""
    if not tokens:
        raise PatchError("cannot remove the document root")
    parent, key = _parent_and_key(document, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise PatchError(f"member {key!r} does not exist")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_index(key, len(parent), allow_end=False)]
    else:
        raise PatchError(f"cannot remove from a {type(parent).__name__} value")
    return document


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    """Overwrite the existing value at ``tokens`` and return the document."""
    if not tokens:
        return value
    _get(document, tokens)  # the target must already exist
    return _add(_remove(document, tokens), tokens, value)


def _require(op: dict, index: int, member: str) -> Any:
    if member not in op:
        raise PatchError(f"operation {index} ({op['op']}) requires member {member!r}")
    return op[member]


def _check_operation(op: Any, index: int) -> None:
    if not isinstance(op, dict):
        raise PatchError(f"operation {index} must be an object")
    name = op.get("op")
    if name not in _OPS:
        raise PatchError(f"operation {index} has unknown op {name!r}")
    if not isinstance(op.get("path"), str):
        raise PatchError(f"operation {index} requires a string 'path'")
    if name in ("add", "replace", "test"):
        _require(op, index, "value")
    if name in ("move", "copy"):
        source = _require(op, index, "from")
        if not isinstance(source, str):
            raise PatchError(f"operation {index} requires a string 'from'")


def _apply_one(document: Any, op: dict) -> Any:
    name = op["op"]
    tokens = parse_pointer(op["path"])
    if name == "add":
        return _add(document, tokens, copy.deepcopy(op["value"]))
    if name == "replace":
        return _replace(document, tokens, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(document, tokens)
    if name == "test":
        if not _json_equal(_get(document, tokens), op["value"]):
            raise PatchError(f"test failed at {op['path']!r}")
        return document
    source = parse_pointer(op["from"])
    if name == "copy":
        value = copy.deepcopy(_get(document, source))
        return _add(document, tokens, value)
    # move
    if len(tokens) > len(source) and tokens[: len(source)] == source:
        raise PatchError("cannot move a value into one of its own children")
    value = _get(document, source)
    document = _remove(document, source)
    return _add(document, tokens, value)


def apply_patch(document: Any, patch: list) -> Any:
    """Apply the RFC 6902 ``patch`` to ``document`` and return the result.

    Args:
        document: Any JSON value.  It is deep-copied and never mutated.
        patch: A list of operation dicts, applied in order.

    Returns:
        The patched document as a new object.

    Raises:
        PatchError: The patch is malformed or an operation fails.  The
            caller's document is left unchanged because every operation
            works on a private copy.
    """
    if not isinstance(patch, list):
        raise PatchError(f"patch must be a list, got {type(patch).__name__}")
    for index, op in enumerate(patch):
        _check_operation(op, index)
    result = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            result = _apply_one(result, op)
        except PatchError as exc:
            raise PatchError(f"operation {index} failed: {exc}") from exc
    return result
