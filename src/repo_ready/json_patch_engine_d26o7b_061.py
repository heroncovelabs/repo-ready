"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

``apply_patch`` works on a deep copy of the target document, so the caller's
input is never mutated.  If any operation fails, the copy is discarded and a
:class:`JsonPatchError` is raised: the result is all-or-nothing.

JSON Pointer rules enforced here (RFC 6901):

* a non-empty pointer must start with ``/``;
* ``~1`` unescapes to ``/`` and ``~0`` to ``~``; any other ``~`` is invalid;
* array indices are ``0`` or digits without leading zeros; ``-`` addresses the
  end of an array and is only valid for ``add``.

Patch operations (RFC 6902) are ``add``, ``remove``, ``replace``, ``move``,
``copy`` and ``test``.  ``test`` uses JSON equality, where ``true`` and ``1``
are different values.  Only the standard library is used.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "OPERATIONS",
    "apply_patch",
    "json_equal",
    "parse_pointer",
    "unescape_token",
]

OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})

_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")


class JsonPatchError(Exception):
    """Raised for any invalid patch, pointer, or failed ``test`` operation."""


class JsonPointerError(JsonPatchError):
    """Raised for a malformed JSON Pointer or an unresolvable reference."""


def unescape_token(token: str) -> str:
    """Decode one reference token: ``~1`` -> ``/`` then ``~0`` -> ``~``."""
    result = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            nxt = token[i + 1] if i + 1 < len(token) else ""
            if nxt == "0":
                result.append("~")
            elif nxt == "1":
                result.append("/")
            else:
                raise JsonPointerError(f"invalid escape '~{nxt}' in token {token!r}")
            i += 2
        else:
            result.append(ch)
            i += 1
    return "".join(result)


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def json_equal(a: Any, b: Any) -> bool:
    """JSON value equality that does not treat ``True`` as equal to ``1``."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    return False


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    if allow_end and token == "-":
        return length
    if not _INDEX_RE.match(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range (length {length})")
    return index


def _resolve_parent(doc: Any, tokens: list[str]) -> tuple[Any, str]:
    """Return ``(container, last_token)`` for a non-empty token list."""
    node = doc
    for tok in tokens[:-1]:
        if isinstance(node, dict):
            if tok not in node:
                raise JsonPointerError(f"missing parent key {tok!r}")
            node = node[tok]
        elif isinstance(node, list):
            node = node[_array_index(tok, len(node), allow_end=False)]
        else:
            raise JsonPointerError(f"cannot traverse into scalar at {tok!r}")
    return node, tokens[-1]


def _get(doc: Any, tokens: list[str]) -> Any:
    if not tokens:
        return doc
    parent, last = _resolve_parent(doc, tokens)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"missing key {last!r}")
        return parent[last]
    if isinstance(parent, list):
        return parent[_array_index(last, len(parent), allow_end=False)]
    raise JsonPointerError(f"cannot read into scalar at {last!r}")


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, last = _resolve_parent(doc, tokens)
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(last, len(parent), allow_end=True), value)
    else:
        raise JsonPointerError(f"cannot add into scalar at {last!r}")
    return doc


def _remove(doc: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent, last = _resolve_parent(doc, tokens)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"missing key {last!r}")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_array_index(last, len(parent), allow_end=False)]
    else:
        raise JsonPointerError(f"cannot remove from scalar at {last!r}")
    return doc


def _replace(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    _get(doc, tokens)  # target must exist
    return _add(_remove(doc, tokens), tokens, value)


def _require(op: dict[str, Any], member: str, index: int) -> Any:
    if member not in op:
        raise JsonPatchError(f"operation {index} ({op.get('op')}) is missing '{member}'")
    return op[member]


def _require_pointer(op: dict[str, Any], member: str, index: int) -> list[str]:
    value = _require(op, member, index)
    try:
        return parse_pointer(value)
    except JsonPatchError as exc:
        raise JsonPatchError(f"operation {index}: invalid '{member}': {exc}") from exc


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input ``document`` and ``patch`` are not modified.  On any failure a
    :class:`JsonPatchError` is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    work = copy.deepcopy(document)
    for index, op in enumerate(patch):
        if not isinstance(op, dict):
            raise JsonPatchError(f"operation {index} is not an object")
        name = op.get("op")
        if name not in OPERATIONS:
            raise JsonPatchError(f"operation {index} has unknown op {name!r}")
        path = _require_pointer(op, "path", index)

        if name == "add":
            work = _add(work, path, copy.deepcopy(_require(op, "value", index)))
        elif name == "remove":
            work = _remove(work, path)
        elif name == "replace":
            work = _replace(work, path, copy.deepcopy(_require(op, "value", index)))
        elif name in ("move", "copy"):
            source = _require_pointer(op, "from", index)
            if name == "move":
                if path[: len(source)] == source and len(path) > len(source):
                    raise JsonPatchError(
                        f"operation {index}: cannot move a location into its own descendant"
                    )
                value = _get(work, source)
                work = _remove(work, source)
            else:
                value = copy.deepcopy(_get(work, source))
            work = _add(work, path, value)
        elif name == "test":
            actual = _get(work, path)
            expected = _require(op, "value", index)
            if not json_equal(actual, expected):
                raise JsonPatchError(f"operation {index}: test failed at {op['path']!r}")
    return work
