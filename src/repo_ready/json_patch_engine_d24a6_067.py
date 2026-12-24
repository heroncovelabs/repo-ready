"""Apply RFC 6902 JSON Patch documents with RFC 6901 pointers and atomic rollback.

:func:`apply_patch` never mutates the caller's document or patch.  It works on
a deep copy and returns the patched copy only when every operation succeeds;
any failure raises :class:`PatchError` and no partial result escapes, so the
caller's data is left exactly as it was (the rollback is implicit).

Pointers
--------
A JSON Pointer is either the empty string (the whole document) or a sequence
of ``/``-prefixed reference tokens.  Within a token ``~1`` decodes to ``/``
and ``~0`` decodes to ``~``; any other ``~`` escape is malformed.  Array
elements are addressed by a decimal index without leading zeros (``0`` is
allowed); ``-`` addresses the position after the last element and is only
valid for ``add``.  Pointers are validated before traversal and every failure
raises :class:`PointerError` (a subclass of :class:`PatchError`).

Operations
----------
``add``      insert a member or array element (array insert shifts later items)
``remove``   delete the target; it must exist
``replace``  overwrite the target; it must exist
``move``     remove ``from`` and add its value at ``path``; ``from`` must not be
             a proper prefix of ``path`` (no moving a value into itself)
``copy``     add a deep copy of the value at ``from`` to ``path``
``test``     the value at ``path`` must equal ``value`` (JSON equality, so
             ``1`` and ``1.0`` are equal but ``true`` and ``1`` are not)

Only the Python standard library is used.
"""

import copy
from typing import Any

__all__ = ["PatchError", "PointerError", "apply_patch", "parse_pointer"]

_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class PatchError(Exception):
    """Raised when a patch document or one of its operations is invalid."""


class PointerError(PatchError):
    """Raised when a JSON Pointer string is malformed or does not resolve."""


def _unescape(token: str, pointer: str) -> str:
    """Decode the ``~0`` and ``~1`` escapes of one reference token."""
    out = []
    index = 0
    while index < len(token):
        char = token[index]
        if char == "~":
            following = token[index + 1 : index + 2]
            if following == "0":
                out.append("~")
            elif following == "1":
                out.append("/")
            else:
                raise PointerError(f"invalid escape '~{following}' in pointer {pointer!r}")
            index += 2
            continue
        out.append(char)
        index += 1
    return "".join(out)


def parse_pointer(pointer: Any) -> list[str]:
    """Split a JSON Pointer into its unescaped reference tokens.

    Args:
        pointer: A ``str``.  ``""`` designates the whole document and yields
            an empty list.  Otherwise it must start with ``/``.

    Returns:
        The list of unescaped reference tokens.

    Raises:
        PointerError: if ``pointer`` is not a string, does not start with
            ``/`` or contains an invalid ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise PointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [_unescape(token, pointer) for token in pointer[1:].split("/")]


def _array_index(token: str, pointer: str, length: int, allow_end: bool) -> int:
    """Validate an array index token and return it as an ``int``.

    ``allow_end`` permits ``-`` (the position after the last element).
    """
    if allow_end and token == "-":
        return length
    if not token.isascii() or not token.isdigit():
        raise PointerError(f"invalid array index {token!r} in pointer {pointer!r}")
    if len(token) > 1 and token[0] == "0":
        raise PointerError(f"array index has leading zero {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise PointerError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def _container_for(document: Any, tokens: list[str], pointer: str) -> Any:
    """Return the container that holds the target of ``tokens``.

    Every token except the last is resolved; a missing or non-container
    parent raises :class:`PointerError`.
    """
    node = document
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise PointerError(f"missing member {token!r} in pointer {pointer!r}")
            node = node[token]
        elif isinstance(node, list):
            node = node[_array_index(token, pointer, len(node), allow_end=False)]
        else:
            raise PointerError(f"cannot traverse scalar at {token!r} in pointer {pointer!r}")
    return node


def _resolve(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` designates; raises if it is absent."""
    tokens = parse_pointer(pointer)
    if not tokens:
        return document
    parent = _container_for(document, tokens[:-1], pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PointerError(f"missing member {last!r} in pointer {pointer!r}")
        return parent[last]
    if isinstance(parent, list):
        return parent[_array_index(last, pointer, len(parent), allow_end=False)]
    raise PointerError(f"cannot traverse scalar at {last!r} in pointer {pointer!r}")


def _insert(document: Any, tokens: list[str], pointer: str, value: Any) -> Any:
    """Add ``value`` at ``tokens`` and return the (possibly new) root."""
    if not tokens:
        return value
    parent = _container_for(document, tokens[:-1], pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(last, pointer, len(parent), allow_end=True), value)
    else:
        raise PointerError(f"cannot add into scalar in pointer {pointer!r}")
    return document


def _delete(document: Any, tokens: list[str], pointer: str) -> Any:
    """Remove the target at ``tokens`` (which must exist) and return the root."""
    if not tokens:
        raise PatchError("cannot remove the document root")
    parent = _container_for(document, tokens[:-1], pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PointerError(f"missing member {last!r} in pointer {pointer!r}")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_array_index(last, pointer, len(parent), allow_end=False)]
    else:
        raise PointerError(f"cannot remove from scalar in pointer {pointer!r}")
    return document


def _replace(document: Any, tokens: list[str], pointer: str, value: Any) -> Any:
    """Overwrite the existing target at ``tokens`` and return the root."""
    if not tokens:
        return value
    _resolve(document, pointer)  # raises when the target is absent
    parent = _container_for(document, tokens[:-1], pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    else:
        parent[_array_index(last, pointer, len(parent), allow_end=False)] = value
    return document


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


def _require(operation: dict, index: int, name: str) -> Any:
    if name not in operation:
        raise PatchError(f"operation {index} ({operation['op']}) is missing '{name}'")
    return operation[name]


def _apply_one(document: Any, index: int, operation: dict) -> Any:
    """Apply one validated operation to ``document`` and return the new root."""
    op = operation.get("op")
    if not isinstance(op, str) or op not in _OPERATIONS:
        raise PatchError(f"operation {index} has unsupported op {op!r}")
    path = _require(operation, index, "path")
    if not isinstance(path, str):
        raise PatchError(f"operation {index} path must be a string")
    tokens = parse_pointer(path)

    if op == "add":
        return _insert(document, tokens, path, copy.deepcopy(_require(operation, index, "value")))
    if op == "remove":
        return _delete(document, tokens, path)
    if op == "replace":
        return _replace(document, tokens, path, copy.deepcopy(_require(operation, index, "value")))
    if op == "test":
        expected = _require(operation, index, "value")
        actual = _resolve(document, path)
        if not _json_equal(actual, expected):
            raise PatchError(f"operation {index} test failed at {path!r}")
        return document

    source = _require(operation, index, "from")
    if not isinstance(source, str):
        raise PatchError(f"operation {index} from must be a string")
    source_tokens = parse_pointer(source)
    if op == "copy":
        value = copy.deepcopy(_resolve(document, source))
        return _insert(document, tokens, path, value)

    # move
    if len(tokens) > len(source_tokens) and tokens[: len(source_tokens)] == source_tokens:
        raise PatchError(f"operation {index} cannot move {source!r} into its own descendant {path!r}")
    value = _resolve(document, source)
    document = _delete(document, source_tokens, source)
    return _insert(document, tokens, path, value)


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply an RFC 6902 patch to a copy of ``document``.

    Args:
        document: Any JSON value (``dict``, ``list``, ``str``, number,
            ``bool`` or ``None``).  It is never modified.
        patch: A list of operation objects.  Each needs ``op`` and ``path``;
            ``add``/``replace``/``test`` also need ``value`` and
            ``move``/``copy`` also need ``from``.

    Returns:
        The patched document.  If any operation fails, :class:`PatchError` is
        raised and no partial result is returned, so the caller's data is
        unchanged (atomic rollback).

    Raises:
        PatchError: if the patch is not a list of valid operations or an
            operation cannot be applied (failed ``test``, missing target,
            bad index, move into own descendant, ...).
        PointerError: (subclass of PatchError) for malformed pointers.
    """
    if not isinstance(patch, list):
        raise PatchError(f"patch must be a list, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        if not isinstance(operation, dict):
            raise PatchError(f"operation {index} must be an object, got {type(operation).__name__}")
        working = _apply_one(working, index, operation)
    return working
