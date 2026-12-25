"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

The public entry point is :func:`apply_patch`.  It never mutates its inputs:
the patch is applied to a deep copy of the document, and the copy is returned
only when every operation succeeds.  Any failure raises :class:`PatchError`
and the caller's document is left untouched, which gives atomic rollback.

Pointers
--------
``""`` addresses the whole document.  Any other pointer starts with ``/`` and
each reference token is unescaped with ``~1`` -> ``/`` and ``~0`` -> ``~``.
A ``~`` followed by anything else is rejected.  Traversal works over dicts
(member names) and lists (decimal indices without leading zeros).  The token
``-`` addresses the position after the last element and is only valid as the
final token of an ``add``.

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` behave as
described in RFC 6902.  Additional safety rules:

* a parent that does not exist is an error;
* list indices must be in range (``add`` may use ``len(list)``);
* ``move`` may not place a value inside its own source location;
* the document root cannot be removed or moved.

Patch operations are validated for shape before they run; a malformed
operation raises :class:`PatchError` naming its position in the patch.
"""

import copy
from typing import Any

__all__ = ["PatchError", "apply_patch", "json_equal", "parse_pointer"]

_OPS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class PatchError(ValueError):
    """Raised for a malformed pointer, a malformed patch or a failed operation."""


def _unescape(token: str, pointer: str) -> str:
    out = []
    index = 0
    while index < len(token):
        char = token[index]
        if char == "~":
            if index + 1 >= len(token) or token[index + 1] not in "01":
                raise PatchError(f"invalid escape sequence in pointer {pointer!r}")
            out.append("/" if token[index + 1] == "1" else "~")
            index += 2
        else:
            out.append(char)
            index += 1
    return "".join(out)


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of an RFC 6901 ``pointer``.

    ``""`` gives ``[]``.  ``"/a~1b/~0"`` gives ``["a/b", "~"]``.  A non-empty
    pointer that does not start with ``/``, or that contains an invalid ``~``
    escape, raises :class:`PatchError`.  A non-string raises ``TypeError``.
    """
    if not isinstance(pointer, str):
        raise TypeError(f"pointer must be a str, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PatchError(f"pointer must be empty or start with '/': {pointer!r}")
    return [_unescape(token, pointer) for token in pointer[1:].split("/")]


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values as RFC 6902 ``test`` requires.

    Booleans only equal booleans, so ``true`` is not equal to ``1``.  Numbers
    compare by value, objects by key set and member values, and arrays by
    length and element order.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right)
        )
    if left is None or right is None:
        return left is None and right is None
    return isinstance(left, str) and isinstance(right, str) and left == right


def _index(token: str, length: int, pointer: str, allow_end: bool) -> int:
    """Validate a list index token against a list of ``length`` elements."""
    if not (token.isascii() and token.isdigit()) or (len(token) > 1 and token[0] == "0"):
        raise PatchError(f"invalid array index {token!r} in pointer {pointer!r}")
    number = int(token)
    limit = length + 1 if allow_end else length
    if number >= limit:
        raise PatchError(f"array index {number} out of range in pointer {pointer!r}")
    return number


def _child(node: Any, token: str, pointer: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise PatchError(f"member {token!r} does not exist in pointer {pointer!r}")
        return node[token]
    if isinstance(node, list):
        return node[_index(token, len(node), pointer, False)]
    raise PatchError(f"cannot traverse into a scalar in pointer {pointer!r}")


def _get(document: Any, tokens: list[str], pointer: str) -> Any:
    node = document
    for token in tokens:
        node = _child(node, token, pointer)
    return node


def _add(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = _get(document, tokens[:-1], pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            parent.append(value)
        else:
            parent.insert(_index(last, len(parent), pointer, True), value)
    else:
        raise PatchError(f"cannot add into a scalar at pointer {pointer!r}")
    return document


def _remove(document: Any, pointer: str) -> tuple[Any, Any]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise PatchError("cannot remove the document root")
    parent = _get(document, tokens[:-1], pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PatchError(f"member {last!r} does not exist in pointer {pointer!r}")
        removed = parent.pop(last)
    elif isinstance(parent, list):
        removed = parent.pop(_index(last, len(parent), pointer, False))
    else:
        raise PatchError(f"cannot remove from a scalar at pointer {pointer!r}")
    return document, removed


def _replace(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    _get(document, tokens, pointer)  # the target must exist
    document, _ = _remove(document, pointer)
    return _add(document, pointer, value)


def _move(document: Any, source: str, target: str) -> Any:
    source_tokens = parse_pointer(source)
    target_tokens = parse_pointer(target)
    if len(target_tokens) > len(source_tokens) and target_tokens[: len(source_tokens)] == source_tokens:
        raise PatchError(f"cannot move {source!r} into its own descendant {target!r}")
    document, value = _remove(document, source)
    return _add(document, target, value)


def _apply_one(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise PatchError("operation must be an object")
    name = operation.get("op")
    if not isinstance(name, str) or name not in _OPS:
        raise PatchError(f"unknown operation {name!r}")
    path = operation.get("path")
    if not isinstance(path, str):
        raise PatchError(f"{name} requires a string 'path'")
    if name in ("add", "replace", "test") and "value" not in operation:
        raise PatchError(f"{name} requires a 'value'")
    if name in ("move", "copy"):
        source = operation.get("from")
        if not isinstance(source, str):
            raise PatchError(f"{name} requires a string 'from'")

    if name == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if name == "remove":
        return _remove(document, path)[0]
    if name == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if name == "move":
        return _move(document, source, path)
    if name == "copy":
        value = copy.deepcopy(_get(document, parse_pointer(source), source))
        return _add(document, path, value)
    actual = _get(document, parse_pointer(path), path)
    if not json_equal(actual, operation["value"]):
        raise PatchError(f"test failed at pointer {path!r}")
    return document


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply the RFC 6902 ``patch`` to ``document`` and return the result.

    ``patch`` must be a list of operation objects.  The inputs are never
    modified.  If any operation fails, :class:`PatchError` is raised and no
    partial result is returned, so the caller's document stays as it was.
    """
    if not isinstance(patch, list):
        raise PatchError(f"patch must be a list, got {type(patch).__name__}")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply_one(result, operation)
        except PatchError as exc:
            raise PatchError(f"operation {position} failed: {exc}") from None
    return result
