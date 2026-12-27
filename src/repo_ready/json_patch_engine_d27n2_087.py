"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

:func:`apply_patch` never mutates its inputs. The patch is applied to a deep
copy of the document, operation by operation; if any operation fails the copy
is discarded and :class:`JSONPatchError` is raised, so the caller never sees a
partially applied patch (atomic rollback).

Pointers
--------
``~1`` decodes to ``/`` and ``~0`` decodes to ``~`` (in that order, per RFC
6901 section 4). Any other ``~`` sequence is an error. Array indices must be
canonical base-10 integers (``0`` or no leading zeros); ``-`` is only valid as
the final token of an ``add`` target, meaning "append".
"""

from __future__ import annotations

import copy
import re
from typing import Any, List, Mapping, Sequence

__all__ = ["JSONPatchError", "apply_patch", "parse_pointer", "escape_token", "unescape_token"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JSONPatchError(ValueError):
    """Raised for malformed pointers, malformed operations and failed operations."""


def escape_token(token: str) -> str:
    """Escape a reference token for use inside a JSON Pointer."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Decode one reference token (``~1`` first, then ``~0``)."""
    if re.search(r"~(?![01])", token):
        raise JSONPatchError(f"invalid escape sequence in pointer token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    The empty string denotes the whole document and yields ``[]``. Any other
    pointer must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JSONPatchError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JSONPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    """Validate an array index token. ``allow_end`` admits ``length`` (insert position)."""
    if not _INDEX_RE.fullmatch(token):
        raise JSONPatchError(f"invalid array index {token!r}")
    index = int(token)
    upper = length if allow_end else length - 1
    if index > upper:
        raise JSONPatchError(f"array index {index} out of range")
    return index


def _get_parent(doc: Any, tokens: Sequence[str]) -> Any:
    """Walk all but the last token, returning the container that holds the target."""
    node = doc
    for tok in tokens:
        if isinstance(node, dict):
            if tok not in node:
                raise JSONPatchError(f"missing path segment {tok!r}")
            node = node[tok]
        elif isinstance(node, list):
            node = node[_array_index(tok, len(node), allow_end=False)]
        else:
            raise JSONPatchError(f"cannot traverse into scalar at {tok!r}")
    return node


def _resolve(doc: Any, tokens: Sequence[str]) -> Any:
    """Return the value at ``tokens`` (must exist)."""
    if not tokens:
        return doc
    parent = _get_parent(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JSONPatchError(f"path does not exist: {last!r}")
        return parent[last]
    if isinstance(parent, list):
        return parent[_array_index(last, len(parent), allow_end=False)]
    raise JSONPatchError(f"cannot traverse into scalar at {last!r}")


def _json_equal(a: Any, b: Any) -> bool:
    """Equality for JSON values where booleans never equal numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (Mapping, list)) or isinstance(b, (Mapping, list)):
        return False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    return type(a) is type(b) and a == b


def _add(doc: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _get_parent(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(last, len(parent), allow_end=True), value)
    else:
        raise JSONPatchError(f"cannot add into scalar at {last!r}")
    return doc


def _remove(doc: Any, tokens: List[str]) -> Any:
    if not tokens:
        raise JSONPatchError("cannot remove the whole document")
    parent = _get_parent(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JSONPatchError(f"path does not exist: {last!r}")
        del parent[last]
    elif isinstance(parent, list):
        if last == "-":
            raise JSONPatchError("'-' is not a valid index for remove")
        del parent[_array_index(last, len(parent), allow_end=False)]
    else:
        raise JSONPatchError(f"cannot remove from scalar at {last!r}")
    return doc


def _replace(doc: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    _resolve(doc, tokens)  # target must exist
    parent = _get_parent(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    else:
        parent[_array_index(last, len(parent), allow_end=False)] = value
    return doc


def _is_prefix(prefix: Sequence[str], tokens: Sequence[str]) -> bool:
    return len(prefix) <= len(tokens) and list(tokens[: len(prefix)]) == list(prefix)


def _apply_one(doc: Any, op: Mapping[str, Any]) -> Any:
    if not isinstance(op, Mapping):
        raise JSONPatchError("each operation must be an object")
    name = op.get("op")
    if name not in _OPS:
        raise JSONPatchError(f"unknown or missing op: {name!r}")
    if "path" not in op:
        raise JSONPatchError(f"{name} operation requires 'path'")
    tokens = parse_pointer(op["path"])

    if name in ("add", "replace", "test"):
        if "value" not in op:
            raise JSONPatchError(f"{name} operation requires 'value'")
        value = copy.deepcopy(op["value"])

    if name in ("move", "copy"):
        if "from" not in op:
            raise JSONPatchError(f"{name} operation requires 'from'")
        from_tokens = parse_pointer(op["from"])
        if name == "move" and _is_prefix(from_tokens, tokens) and from_tokens != tokens:
            raise JSONPatchError("cannot move a location into its own descendant")
        moved = _resolve(doc, from_tokens)
        if name == "copy":
            moved = copy.deepcopy(moved)
        if name == "move":
            if from_tokens == tokens:
                return doc
            doc = _remove(doc, from_tokens)
        # The value is inserted at the target location, which must be valid
        # in the updated document.
        return _add(doc, tokens, moved)

    if name == "add":
        return _add(doc, tokens, value)
    if name == "remove":
        return _remove(doc, tokens)
    if name == "replace":
        return _replace(doc, tokens, value)
    # test
    actual = _resolve(doc, tokens)
    if not _json_equal(actual, value):
        raise JSONPatchError(f"test failed at {op['path']!r}")
    return doc


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input ``document`` and ``patch`` are not modified. If any operation
    fails, :class:`JSONPatchError` is raised and no result is returned, so
    partial application is impossible.
    """
    if not isinstance(patch, Sequence) or isinstance(patch, (str, bytes)):
        raise JSONPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            working = _apply_one(working, op)
        except JSONPatchError as exc:
            raise JSONPatchError(f"operation {index} failed: {exc}") from None
    return working
