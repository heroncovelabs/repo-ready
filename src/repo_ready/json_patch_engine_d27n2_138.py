"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

The entry point is :func:`apply_patch`.  It never mutates the document it is
given: the patch is applied to a deep copy, and that copy is only returned
when every operation succeeds.  Any failure raises :class:`JsonPatchError`
and the caller's document is left untouched, which gives atomic rollback.

Pointers
--------
``~1`` decodes to ``/`` and ``~0`` decodes to ``~``.  Any other ``~``
sequence is invalid.  Array indices must be ``0`` or a decimal number without
leading zeros.  ``-`` addresses the position after the last element and is
only valid for ``add``.

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` behave as
described in RFC 6902.  ``move`` refuses to move a location into its own
descendant.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "parse_pointer", "resolve_pointer", "apply_patch"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(Exception):
    """Raised for any invalid pointer, invalid patch or failed operation."""


def _unescape(token: str) -> str:
    out = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            nxt = token[i + 1 : i + 2]
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise JsonPatchError(f"invalid escape in pointer token {token!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of an RFC 6901 pointer."""
    if not isinstance(pointer, str):
        raise JsonPatchError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    return [_unescape(tok) for tok in pointer[1:].split("/")]


def _array_index(token: str, length: int, *, allow_end: bool = False) -> int:
    if allow_end and token == "-":
        return length
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container))]
    raise JsonPatchError(f"cannot traverse into scalar value at {token!r}")


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``doc`` without copying it."""
    node = doc
    for token in parse_pointer(pointer):
        node = _child(node, token)
    return node


def _parent(doc: Any, tokens: list[str]) -> Any:
    """Return the container that holds the location named by ``tokens``."""
    node = doc
    for token in tokens[:-1]:
        node = _child(node, token)
    return node


def _json_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return a == b


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(doc, tokens)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(key, len(parent), allow_end=True), value)
    else:
        raise JsonPatchError("cannot add into a scalar value")
    return doc


def _remove(doc: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(doc, tokens)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_array_index(key, len(parent))]
    else:
        raise JsonPatchError("cannot remove from a scalar value")
    return doc


def _replace(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(doc, tokens)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_array_index(key, len(parent))] = value
    else:
        raise JsonPatchError("cannot replace inside a scalar value")
    return doc


def _require(op: dict, index: int, name: str) -> Any:
    if name not in op:
        raise JsonPatchError(f"operation {index} ({op.get('op')}) requires {name!r}")
    return op[name]


def _apply_one(doc: Any, index: int, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    kind = op.get("op")
    if kind not in _OPS:
        raise JsonPatchError(f"operation {index} has unknown op {kind!r}")
    path = _require(op, index, "path")
    tokens = parse_pointer(path)

    if kind == "add":
        return _add(doc, tokens, copy.deepcopy(_require(op, index, "value")))
    if kind == "remove":
        return _remove(doc, tokens)
    if kind == "replace":
        return _replace(doc, tokens, copy.deepcopy(_require(op, index, "value")))
    if kind == "test":
        actual = resolve_pointer(doc, path)
        expected = _require(op, index, "value")
        if not _json_equal(actual, expected):
            raise JsonPatchError(f"test operation {index} failed at {path!r}")
        return doc

    source = _require(op, index, "from")
    source_tokens = parse_pointer(source)
    if kind == "move":
        if len(tokens) > len(source_tokens) and tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError("cannot move a location into its own descendant")
        value = resolve_pointer(doc, source)
        doc = _remove(doc, source_tokens)
        return _add(doc, tokens, value)
    # copy
    value = copy.deepcopy(resolve_pointer(doc, source))
    return _add(doc, tokens, value)


def apply_patch(doc: Any, patch: list) -> Any:
    """Apply an RFC 6902 ``patch`` to ``doc`` and return the patched copy.

    The input ``doc`` and ``patch`` are never modified.  If any operation
    fails, :class:`JsonPatchError` is raised and no partial result escapes.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(doc)
    for index, op in enumerate(patch):
        result = _apply_one(result, index, op)
    return result
