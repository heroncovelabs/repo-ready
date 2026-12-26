"""Apply RFC 6902 JSON Patch documents with atomic rollback.

Pointers follow RFC 6901: the empty string addresses the whole document and
any other pointer must start with ``/``.  Reference tokens are unescaped with
``~1`` -> ``/`` and then ``~0`` -> ``~``; a ``~`` that is not followed by ``0``
or ``1`` is malformed.  Array indices must be ``0`` or a decimal number without
leading zeros.  ``-`` denotes the position after the last element and is only
valid as the final token of an ``add`` path.

:func:`apply_patch` never mutates its inputs.  Every operation is applied to a
deep copy of the document, so when any operation fails the caller receives an
exception and the original document is untouched (atomic rollback).

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` behave as
described in RFC 6902.  ``move`` refuses a ``from`` location that is a proper
prefix of ``path`` (moving a value into its own descendant).  Removing the
whole document is rejected because it has no parent.

Only the Python standard library is used.
"""

import copy
import re

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_TILDE_RE = re.compile(r"~(?![01])")
_OPS_WITH_VALUE = frozenset({"add", "replace", "test"})
_OPS_WITH_FROM = frozenset({"move", "copy"})
_KNOWN_OPS = _OPS_WITH_VALUE | _OPS_WITH_FROM | {"remove"}


class JsonPatchError(Exception):
    """Raised for malformed pointers, malformed patches and failed operations."""


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of an RFC 6901 JSON Pointer.

    Raises :class:`JsonPatchError` when ``pointer`` is not a string, does not
    start with ``/`` (unless it is empty) or contains an invalid ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_TILDE_RE.search(raw):
            raise JsonPatchError(f"invalid '~' escape in pointer: {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _parse_index(token: str, length: int, allow_end: bool) -> int:
    """Return the list index named by ``token`` for a list of ``length`` items."""
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length + 1 if allow_end else length
    if index >= limit:
        raise JsonPatchError(f"array index {index} out of range for length {length}")
    return index


def _child(node, token: str):
    """Return the direct child of ``node`` named by ``token``."""
    if isinstance(node, dict):
        if token not in node:
            raise JsonPatchError(f"member {token!r} does not exist")
        return node[token]
    if isinstance(node, list):
        return node[_parse_index(token, len(node), allow_end=False)]
    raise JsonPatchError(f"cannot descend into scalar with token {token!r}")


def _get(root, tokens: list[str]):
    node = root
    for token in tokens:
        node = _child(node, token)
    return node


def _add(root, tokens: list[str], value):
    if not tokens:
        return value
    parent = _get(root, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            parent.append(value)
        else:
            parent.insert(_parse_index(last, len(parent), allow_end=True), value)
    else:
        raise JsonPatchError("parent of add target is not a container")
    return root


def _remove(root, tokens: list[str]):
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _get(root, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"member {last!r} does not exist")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_parse_index(last, len(parent), allow_end=False)]
    else:
        raise JsonPatchError("parent of remove target is not a container")
    return root


def _json_equal(left, right) -> bool:
    """Compare JSON values; booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    return left == right


def _require_str(op: dict, field: str, index: int) -> str:
    if not isinstance(op.get(field), str):
        raise JsonPatchError(f"operation {index}: '{field}' must be a string")
    return op[field]


def _apply_one(root, op, index: int):
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    name = op.get("op")
    if name not in _KNOWN_OPS:
        raise JsonPatchError(f"operation {index}: unknown op {name!r}")
    path = parse_pointer(_require_str(op, "path", index))
    if name in _OPS_WITH_VALUE and "value" not in op:
        raise JsonPatchError(f"operation {index}: '{name}' requires 'value'")

    if name == "add":
        return _add(root, path, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(root, path)
    if name == "replace":
        _get(root, path)
        return _add(_remove(root, path) if path else root, path, copy.deepcopy(op["value"]))
    if name == "test":
        if not _json_equal(_get(root, path), op["value"]):
            raise JsonPatchError(f"operation {index}: test failed at {op['path']!r}")
        return root

    source = parse_pointer(_require_str(op, "from", index))
    if name == "move":
        if len(path) > len(source) and path[: len(source)] == source:
            raise JsonPatchError(f"operation {index}: cannot move a location into its own descendant")
        value = _get(root, source)
        root = _remove(root, source)
        return _add(root, path, value)
    value = copy.deepcopy(_get(root, source))
    return _add(root, path, value)


def apply_patch(document, patch):
    """Apply the RFC 6902 operation list ``patch`` to ``document``.

    Returns the patched document as a new object; ``document`` and ``patch``
    are never modified.  If any operation fails, :class:`JsonPatchError` is
    raised and no result is produced, so the caller's document is unchanged.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        working = _apply_one(working, op, index)
    return working
