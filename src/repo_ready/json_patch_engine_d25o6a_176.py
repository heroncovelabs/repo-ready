"""Apply RFC 6902 JSON Patch documents with atomic rollback.

Pointers follow RFC 6901: ``""`` addresses the whole document, and any other
pointer is a sequence of ``/``-prefixed reference tokens in which ``~1``
decodes to ``/`` and ``~0`` decodes to ``~``.  A ``~`` that is not followed by
``0`` or ``1`` is malformed.  Array indices must be decimal digits without
leading zeros; ``-`` is accepted only as the end-of-array position of ``add``.

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` behave as
described in RFC 6902.  Additionally:

* a missing parent of the target is an error;
* an array index that is malformed or out of range is an error;
* a ``move`` or ``copy`` source may not be a proper prefix of the
  destination (a location cannot be moved into its own descendant);
* the document root cannot be removed.

:func:`apply_patch` never mutates its arguments.  It works on a deep copy and
returns the patched copy only when every operation succeeds; on any failure a
:class:`PatchError` is raised and nothing is returned, so the caller's document
is left exactly as it was.

Only the Python standard library is used; results are fully deterministic.
"""

import copy
from typing import Any

__all__ = ["OPERATIONS", "PatchError", "apply_patch", "parse_pointer"]

OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class PatchError(ValueError):
    """Raised when a pointer or patch is malformed or cannot be applied."""


def _unescape(token: str, pointer: str) -> str:
    """Decode one RFC 6901 reference token."""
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
                raise PatchError(f"invalid escape '~' in pointer {pointer!r}")
            index += 2
            continue
        out.append(char)
        index += 1
    return "".join(out)


def parse_pointer(pointer: str) -> list[str]:
    """Return the decoded reference tokens of an RFC 6901 JSON Pointer.

    Raises :class:`TypeError` for a non-string pointer and :class:`PatchError`
    when the pointer is not empty and does not start with ``/``, or contains a
    malformed ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise TypeError(f"pointer must be a str, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PatchError(f"pointer must be empty or start with '/': {pointer!r}")
    return [_unescape(token, pointer) for token in pointer[1:].split("/")]


def _index(token: str, container: list, pointer: str, allow_end: bool = False) -> int:
    """Validate ``token`` as an index into ``container``.

    With ``allow_end`` the value ``len(container)`` is also accepted, and the
    token ``-`` denotes that position.
    """
    if allow_end and token == "-":
        return len(container)
    if not (token.isascii() and token.isdigit()) or (len(token) > 1 and token[0] == "0"):
        raise PatchError(f"invalid array index {token!r} in pointer {pointer!r}")
    value = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if value > limit:
        raise PatchError(f"array index {value} out of range in pointer {pointer!r}")
    return value


def _lookup(document: Any, tokens: list[str], pointer: str) -> Any:
    """Return the value addressed by ``tokens``; raise if it does not exist."""
    node = document
    for token in tokens:
        if isinstance(node, dict) and token in node:
            node = node[token]
        elif isinstance(node, list):
            node = node[_index(token, node, pointer)]
        else:
            raise PatchError(f"path {pointer!r} does not exist")
    return node


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    """Return the existing container holding the location named by ``tokens``."""
    parent = _lookup(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise PatchError(f"parent of {pointer!r} is not a container")
    return parent


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    else:
        parent.insert(_index(last, parent, pointer, allow_end=True), value)
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    if not tokens:
        raise PatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PatchError(f"path {pointer!r} does not exist")
        return parent.pop(last)
    return parent.pop(_index(last, parent, pointer))


def _replace(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    _lookup(document, tokens, pointer)
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    else:
        parent[_index(last, parent, pointer)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values; booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if type(left) is not type(right):
        return False
    return left == right


def _is_proper_prefix(source: list[str], destination: list[str]) -> bool:
    return len(destination) > len(source) and destination[: len(source)] == source


def _apply_one(document: Any, operation: Any, index: int) -> Any:
    """Apply one patch operation, returning the new document."""
    if not isinstance(operation, dict):
        raise PatchError(f"operation {index} must be an object")
    name = operation.get("op")
    if name not in OPERATIONS:
        raise PatchError(f"operation {index} has unknown op {name!r}")
    path = operation.get("path")
    if not isinstance(path, str):
        raise PatchError(f"operation {index} requires a string 'path'")
    if name in ("move", "copy") and not isinstance(operation.get("from"), str):
        raise PatchError(f"operation {index} requires a string 'from'")
    if name in ("add", "replace", "test") and "value" not in operation:
        raise PatchError(f"operation {index} requires a 'value'")

    try:
        tokens = parse_pointer(path)
        if name == "remove":
            _remove(document, tokens, path)
            return document
        if name in ("move", "copy"):
            source_pointer = operation["from"]
            source = parse_pointer(source_pointer)
            if name == "move" and _is_proper_prefix(source, tokens):
                raise PatchError(f"cannot move {source_pointer!r} into its own descendant")
            if name == "move":
                value = _remove(document, source, source_pointer)
            else:
                value = copy.deepcopy(_lookup(document, source, source_pointer))
            return _add(document, tokens, value, path)
        value = copy.deepcopy(operation["value"])
        if name == "add":
            return _add(document, tokens, value, path)
        if name == "replace":
            return _replace(document, tokens, value, path)
        target = _lookup(document, tokens, path)
        if not _json_equal(target, value):
            raise PatchError(f"test failed at {path!r}")
        return document
    except PatchError as exc:
        raise PatchError(f"operation {index} ({name}) failed: {exc}") from None


def apply_patch(document: Any, patch: list) -> Any:
    """Apply the RFC 6902 ``patch`` list to ``document`` and return the result.

    Neither argument is mutated.  If any operation fails, :class:`PatchError`
    is raised and no partial result is returned.  A non-list ``patch`` raises
    :class:`PatchError` as well.
    """
    if not isinstance(patch, list):
        raise PatchError(f"patch must be a list, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        working = _apply_one(working, operation, index)
    return working
