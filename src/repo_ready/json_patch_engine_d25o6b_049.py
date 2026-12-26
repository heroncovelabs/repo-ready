"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

``apply_patch`` never mutates its inputs. It works on a deep copy of the
document and returns the patched copy; if any operation fails, the copy is
discarded and the caller's document is left untouched (atomic rollback).

Pointers are validated strictly: only ``~0`` and ``~1`` escapes are accepted,
array indices must be canonical non-negative integers without leading zeros,
and ``-`` is only valid as the final token of an ``add`` operation.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "escape_token",
    "json_equal",
    "parse_pointer",
    "unescape_token",
]

_ARRAY_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_SUPPORTED_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised for malformed patch documents or failing patch operations."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed JSON Pointers or pointers that cannot be resolved."""



def escape_token(token: str) -> str:
    """Escape a reference token per RFC 6901 (``~`` -> ``~0``, ``/`` -> ``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token per RFC 6901.

    ``~1`` is decoded to ``/`` before ``~0`` is decoded to ``~``, so that
    ``~01`` correctly decodes to ``~1``. Any other ``~`` sequence is invalid.
    """
    if "~" not in token:
        return token
    out: list[str] = []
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
                raise JsonPointerError(f"invalid escape '~{nxt}' in token {token!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    The empty string denotes the whole document and yields ``[]``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"JSON Pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality where booleans never equal numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if type(a) is not type(b):
        return False
    return a == b


def _array_index(token: str, container: list[Any], pointer: str, *, for_add: bool) -> int:
    if not _ARRAY_INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(container) if for_add else len(container) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of bounds in {pointer!r}")
    return index


def _resolve_parent(doc: Any, tokens: list[str], pointer: str) -> tuple[Any, str]:
    """Return ``(container, last_token)`` for a non-empty token list."""
    node = doc
    for tok in tokens[:-1]:
        if isinstance(node, dict):
            if tok not in node:
                raise JsonPointerError(f"missing parent {tok!r} in {pointer!r}")
            node = node[tok]
        elif isinstance(node, list):
            if not _ARRAY_INDEX_RE.fullmatch(tok) or int(tok) >= len(node):
                raise JsonPointerError(f"missing parent {tok!r} in {pointer!r}")
            node = node[int(tok)]
        else:
            raise JsonPointerError(f"cannot traverse scalar at {tok!r} in {pointer!r}")
    if not isinstance(node, (dict, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return node, tokens[-1]


def _get(doc: Any, pointer: str) -> Any:
    node = doc
    for tok in parse_pointer(pointer):
        if isinstance(node, dict):
            if tok not in node:
                raise JsonPointerError(f"path not found: {pointer!r}")
            node = node[tok]
        elif isinstance(node, list):
            if not _ARRAY_INDEX_RE.fullmatch(tok) or int(tok) >= len(node):
                raise JsonPointerError(f"path not found: {pointer!r}")
            node = node[int(tok)]
        else:
            raise JsonPointerError(f"path not found: {pointer!r}")
    return node


def _add(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return copy.deepcopy(value)
    parent, last = _resolve_parent(doc, tokens, pointer)
    if isinstance(parent, dict):
        parent[last] = value
    else:
        if last == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(last, parent, pointer, for_add=True), value)
    return doc


def _remove(doc: Any, pointer: str) -> tuple[Any, Any]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent, last = _resolve_parent(doc, tokens, pointer)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"path not found: {pointer!r}")
        return doc, parent.pop(last)
    if last == "-":
        raise JsonPointerError(f"'-' is not a valid index for remove in {pointer!r}")
    index = _array_index(last, parent, pointer, for_add=False)
    return doc, parent.pop(index)


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return copy.deepcopy(value)
    parent, last = _resolve_parent(doc, tokens, pointer)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"path not found: {pointer!r}")
        parent[last] = value
    else:
        if last == "-":
            raise JsonPointerError(f"'-' is not a valid index for replace in {pointer!r}")
        parent[_array_index(last, parent, pointer, for_add=False)] = value
    return doc


def _require(op: dict[str, Any], key: str) -> Any:
    if key not in op:
        raise JsonPatchError(f"operation {op.get('op')!r} requires member {key!r}")
    return op[key]


def _apply_one(doc: Any, op: Any, index: int) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation {index} is not an object")
    name = op.get("op")
    if name not in _SUPPORTED_OPS:
        raise JsonPatchError(f"operation {index} has unsupported op {name!r}")
    path = _require(op, "path")
    if not isinstance(path, str):
        raise JsonPatchError(f"operation {index} path must be a string")

    try:
        if name == "add":
            return _add(doc, path, copy.deepcopy(_require(op, "value")))
        if name == "replace":
            return _replace(doc, path, copy.deepcopy(_require(op, "value")))
        if name == "remove":
            return _remove(doc, path)[0]
        if name == "test":
            expected = _require(op, "value")
            actual = _get(doc, path)
            if not json_equal(actual, expected):
                raise JsonPatchError(f"test operation {index} failed at {path!r}")
            return doc

        src = _require(op, "from")
        if not isinstance(src, str):
            raise JsonPatchError(f"operation {index} from must be a string")
        if name == "copy":
            value = copy.deepcopy(_get(doc, src))
            return _add(doc, path, value)
        # move
        if path != src and path.startswith(src + "/"):
            raise JsonPatchError(f"cannot move {src!r} into its own descendant {path!r}")
        if path == src:
            _get(doc, src)  # must exist
            return doc
        doc, value = _remove(doc, src)
        return _add(doc, path, value)
    except JsonPointerError as exc:
        raise JsonPointerError(f"operation {index} ({name}) failed: {exc}") from exc


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input ``document`` and ``patch`` are never mutated. If any operation
    fails, a ``JsonPatchError`` is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        working = _apply_one(working, op, index)
    return working
