"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` never mutates its inputs.  It works on a deep copy of the
document and only returns that copy when every operation succeeds, so any
failure (including a failing ``test`` operation) leaves the caller's document
untouched; the rollback is therefore atomic by construction.

Errors are raised as :class:`JsonPatchError` (a ``ValueError`` subclass) and
name the failing operation index and pointer, never the offending value.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "JsonPatchError",
    "escape_token",
    "unescape_token",
    "parse_pointer",
    "get_value",
    "apply_patch",
    "json_equal",
]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_ARRAY_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")


class JsonPatchError(ValueError):
    """Raised for malformed pointers, malformed patches, or failed operations."""


def escape_token(token: str) -> str:
    """Escape a reference token per RFC 6901 (``~`` -> ``~0``, ``/`` -> ``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token per RFC 6901.

    ``~1`` is decoded before ``~0`` so that ``~01`` decodes to ``~1``.
    Any ``~`` not followed by ``0`` or ``1`` is invalid.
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
                raise JsonPatchError(f"invalid escape sequence '~' in pointer token {token!r}")
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def parse_pointer(pointer: Any) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` refers to the whole document and yields ``[]``.  Any other pointer
    must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError("JSON Pointer must be empty or start with '/'")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _is_array_index(token: str) -> bool:
    return _ARRAY_INDEX_RE.match(token) is not None


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    """Validate ``token`` as an index into a list of ``length`` items."""
    if not _is_array_index(token):
        raise JsonPatchError("array index must be '0' or a decimal number without leading zeros")
    index = int(token)
    upper = length if allow_end else length - 1
    if index > upper or (not allow_end and index >= length):
        raise JsonPatchError("array index out of range")
    return index


def _resolve_parent(doc: Any, tokens: list[str]) -> Any:
    """Return the container addressed by all but the last token."""
    node = doc
    for depth, tok in enumerate(tokens[:-1]):
        if isinstance(node, Mapping):
            if tok not in node:
                raise JsonPatchError(f"missing parent at depth {depth}")
            node = node[tok]
        elif isinstance(node, list):
            node = node[_array_index(tok, len(node), allow_end=False)]
        else:
            raise JsonPatchError(f"cannot traverse scalar at depth {depth}")
    return node


def get_value(doc: Any, pointer: str) -> Any:
    """Return the value addressed by ``pointer`` within ``doc`` (no copy)."""
    tokens = parse_pointer(pointer)
    node = doc
    for tok in tokens:
        if isinstance(node, Mapping):
            if tok not in node:
                raise JsonPatchError("pointer target does not exist")
            node = node[tok]
        elif isinstance(node, list):
            node = node[_array_index(tok, len(node), allow_end=False)]
        else:
            raise JsonPatchError("cannot traverse scalar")
    return node


def json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality: booleans never equal numbers, numbers compare by value."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    return False


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve_parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, Mapping):
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(last, len(parent), allow_end=True), value)
    else:
        raise JsonPatchError("cannot add into a scalar")
    return doc


def _remove(doc: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _resolve_parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, Mapping):
        if last not in parent:
            raise JsonPatchError("remove target does not exist")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_array_index(last, len(parent), allow_end=False)]
    else:
        raise JsonPatchError("cannot remove from a scalar")
    return doc


def _replace(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve_parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, Mapping):
        if last not in parent:
            raise JsonPatchError("replace target does not exist")
        parent[last] = value
    elif isinstance(parent, list):
        parent[_array_index(last, len(parent), allow_end=False)] = value
    else:
        raise JsonPatchError("cannot replace inside a scalar")
    return doc


def _test(doc: Any, tokens: list[str], value: Any) -> None:
    node = doc
    for tok in tokens:
        if isinstance(node, Mapping):
            if tok not in node:
                raise JsonPatchError("test target does not exist")
            node = node[tok]
        elif isinstance(node, list):
            node = node[_array_index(tok, len(node), allow_end=False)]
        else:
            raise JsonPatchError("cannot traverse scalar")
    if not json_equal(node, value):
        raise JsonPatchError("test operation failed")


def _check_op_shape(index: int, op: Any) -> None:
    if not isinstance(op, Mapping):
        raise JsonPatchError(f"operation {index} is not an object")
    name = op.get("op")
    if name not in OPERATIONS:
        raise JsonPatchError(f"operation {index} has unknown or missing 'op'")
    if "path" not in op or not isinstance(op["path"], str):
        raise JsonPatchError(f"operation {index} requires a string 'path'")
    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError(f"operation {index} ({name}) requires 'value'")
    if name in ("move", "copy"):
        if "from" not in op or not isinstance(op["from"], str):
            raise JsonPatchError(f"operation {index} ({name}) requires a string 'from'")


def _apply_one(doc: Any, index: int, op: Mapping[str, Any]) -> Any:
    name = op["op"]
    path_tokens = parse_pointer(op["path"])
    try:
        if name == "add":
            return _add(doc, path_tokens, copy.deepcopy(op["value"]))
        if name == "remove":
            return _remove(doc, path_tokens)
        if name == "replace":
            return _replace(doc, path_tokens, copy.deepcopy(op["value"]))
        if name == "test":
            _test(doc, path_tokens, op["value"])
            return doc
        from_tokens = parse_pointer(op["from"])
        if name == "copy":
            value = copy.deepcopy(_get_tokens(doc, from_tokens))
            return _add(doc, path_tokens, value)
        # move
        if path_tokens[: len(from_tokens)] == from_tokens and len(path_tokens) > len(from_tokens):
            raise JsonPatchError("cannot move a location into one of its own descendants")
        if path_tokens == from_tokens:
            _get_tokens(doc, from_tokens)  # must exist
            return doc
        value = _get_tokens(doc, from_tokens)
        doc = _remove(doc, from_tokens)
        return _add(doc, path_tokens, value)
    except JsonPatchError as exc:
        raise JsonPatchError(f"operation {index} ({name}) failed: {exc}") from None


def _get_tokens(doc: Any, tokens: list[str]) -> Any:
    node = doc
    for tok in tokens:
        if isinstance(node, Mapping):
            if tok not in node:
                raise JsonPatchError("source does not exist")
            node = node[tok]
        elif isinstance(node, list):
            node = node[_array_index(tok, len(node), allow_end=False)]
        else:
            raise JsonPatchError("cannot traverse scalar")
    return node


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply an RFC 6902 ``patch`` to ``document`` and return the patched copy.

    The input document and patch are not modified.  Operations run in order
    on a working copy; if any operation fails, :class:`JsonPatchError` is
    raised and no partial result escapes, so the caller's document is intact.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        _check_op_shape(index, op)
        working = _apply_one(working, index, op)
    return working
