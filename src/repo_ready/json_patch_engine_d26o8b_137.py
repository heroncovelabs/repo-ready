"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

The public entry point is :func:`apply_patch`.  It never mutates its inputs:
the patch is applied to a deep copy of the document, and the copy is only
returned when every operation succeeds.  Any failure raises
:class:`JsonPatchError` and leaves the caller's document untouched, which
gives atomic rollback semantics.

JSON Pointer (RFC 6901) rules enforced here:

* A pointer is either empty (the whole document) or starts with ``/``.
* ``~1`` decodes to ``/`` and ``~0`` decodes to ``~``; any other ``~``
  sequence is an error.  Decoding is done in the order mandated by the RFC.
* Array indices are ``0`` or a decimal number without leading zeros.  ``-``
  is only valid as the target of ``add`` (append).

Only the Python standard library is used.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "apply_patch",
    "json_equal",
    "parse_pointer",
    "resolve_pointer",
]

_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(Exception):
    """Raised for any invalid pointer, invalid patch or failed operation."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    The empty string denotes the whole document and yields ``[]``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        tokens.append(_unescape(raw, pointer))
    return tokens


def _unescape(token: str, pointer: str) -> str:
    result = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in "01":
                raise JsonPatchError(f"invalid escape in pointer {pointer!r}")
            result.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            result.append(ch)
            i += 1
    return "".join(result)


def _index(container: list[Any], token: str, pointer: str) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    if index >= len(container):
        raise JsonPatchError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found in pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_index(container, token, pointer)]
    raise JsonPatchError(f"cannot traverse scalar value in pointer {pointer!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value addressed by ``pointer`` within ``document``.

    The document is not copied or modified.  Raises :class:`JsonPatchError`
    if any step of the path does not exist.
    """
    node = document
    for token in parse_pointer(pointer):
        node = _child(node, token, pointer)
    return node


def json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality that does not treat ``true`` as ``1``.

    Python's ``==`` considers ``True == 1`` and ``1 == 1.0``; for JSON the
    boolean and numeric types are distinct, so they are compared separately.
    """
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    return a == b


def _split_parent(pointer: str) -> tuple[list[str], str]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("pointer refers to the document root and has no parent")
    return tokens[:-1], tokens[-1]


def _parent_for(document: Any, parent_tokens: list[str], pointer: str) -> Any:
    node = document
    for token in parent_tokens:
        node = _child(node, token, pointer)
    return node


def _add(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return copy.deepcopy(value)
    parent_tokens, last = _split_parent(pointer)
    parent = _parent_for(document, parent_tokens, pointer)
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            parent.append(value)
        else:
            if not _ARRAY_INDEX.fullmatch(last):
                raise JsonPatchError(f"invalid array index {last!r} in pointer {pointer!r}")
            index = int(last)
            if index > len(parent):
                raise JsonPatchError(f"array index {index} out of range in pointer {pointer!r}")
            parent.insert(index, value)
    else:
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return document


def _remove(document: Any, pointer: str) -> Any:
    parent_tokens, last = _split_parent(pointer)
    parent = _parent_for(document, parent_tokens, pointer)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"member {last!r} not found in pointer {pointer!r}")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_index(parent, last, pointer)]
    else:
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return document


def _replace(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return copy.deepcopy(value)
    parent_tokens, last = _split_parent(pointer)
    parent = _parent_for(document, parent_tokens, pointer)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"member {last!r} not found in pointer {pointer!r}")
        parent[last] = value
    elif isinstance(parent, list):
        parent[_index(parent, last, pointer)] = value
    else:
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return document


def _require(op: dict, index: int, key: str) -> Any:
    if key not in op:
        raise JsonPatchError(f"operation {index} is missing '{key}'")
    return op[key]


def _is_prefix(prefix: list[str], tokens: list[str]) -> bool:
    return len(prefix) <= len(tokens) and tokens[: len(prefix)] == prefix


def _apply_one(document: Any, op: Any, index: int) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    name = _require(op, index, "op")
    if name not in _OPERATIONS:
        raise JsonPatchError(f"operation {index} has unknown op {name!r}")
    path = _require(op, index, "path")
    parse_pointer(path)  # validate syntax up front

    if name == "add":
        return _add(document, path, copy.deepcopy(_require(op, index, "value")))
    if name == "remove":
        if path == "":
            raise JsonPatchError("cannot remove the document root")
        return _remove(document, path)
    if name == "replace":
        return _replace(document, path, copy.deepcopy(_require(op, index, "value")))
    if name == "test":
        expected = _require(op, index, "value")
        actual = resolve_pointer(document, path)
        if not json_equal(actual, expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = _require(op, index, "from")
    parse_pointer(source)
    if name == "copy":
        value = copy.deepcopy(resolve_pointer(document, source))
        return _add(document, path, value)

    # move
    if source == path:
        resolve_pointer(document, source)
        return document
    if _is_prefix(parse_pointer(source), parse_pointer(path)):
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value = resolve_pointer(document, source)
    document = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply an RFC 6902 patch and return the patched copy of ``document``.

    ``patch`` must be a list of operation objects.  Operations run in order
    against a deep copy; if any of them fails, :class:`JsonPatchError` is
    raised and neither ``document`` nor ``patch`` has been modified.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        working = _apply_one(working, op, index)
    return working
