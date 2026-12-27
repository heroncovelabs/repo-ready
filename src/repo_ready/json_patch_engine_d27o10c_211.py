"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

``apply_patch`` never mutates the caller's document. It works on a deep copy
and only returns that copy once every operation has succeeded, so any failure
leaves the original untouched (atomic rollback).

JSON Pointers are validated strictly: only ``~0`` and ``~1`` escapes are
accepted, array indices must be canonical non-negative integers within range,
and ``-`` is only valid as the append position of ``add``.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "escape_token",
    "unescape_token",
    "parse_pointer",
    "resolve_pointer",
    "apply_patch",
]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(Exception):
    """Raised for any invalid pointer, invalid patch, or failed operation."""

    def __init__(self, message: str, op_index: int | None = None) -> None:
        super().__init__(message)
        self.op_index = op_index


def escape_token(token: str) -> str:
    """Escape a reference token per RFC 6901 (``~`` -> ``~0``, ``/`` -> ``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token; any ``~`` not followed by ``0`` or ``1`` is an error."""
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
                raise JsonPatchError(f"invalid escape '~{nxt}' in pointer token")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` denotes the whole document and yields ``[]``. Any other pointer must
    start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"JSON Pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _parse_index(token: str) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    return int(token)


def _get_child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        idx = _parse_index(token)
        if idx >= len(container):
            raise JsonPatchError(f"array index {idx} out of range")
        return container[idx]
    raise JsonPatchError("cannot traverse into a scalar value")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value addressed by ``pointer`` within ``document``."""
    value = document
    for token in parse_pointer(pointer):
        value = _get_child(value, token)
    return value


def _json_equal(a: Any, b: Any) -> bool:
    """JSON equality where booleans never equal numbers (``True != 1``)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return a == b


def _split_parent(document: Any, pointer: str) -> tuple[Any, str]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("operation requires a non-root pointer")
    parent = document
    for token in tokens[:-1]:
        parent = _get_child(parent, token)
    return parent, tokens[-1]


def _add(document: Any, path: str, value: Any) -> Any:
    if not parse_pointer(path):
        return value
    parent, last = _split_parent(document, path)
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            parent.append(value)
        else:
            idx = _parse_index(last)
            if idx > len(parent):
                raise JsonPatchError(f"array index {idx} out of range for add")
            parent.insert(idx, value)
    else:
        raise JsonPatchError("parent of add target is not a container")
    return document


def _remove(document: Any, path: str) -> Any:
    if not parse_pointer(path):
        raise JsonPatchError("cannot remove the whole document")
    parent, last = _split_parent(document, path)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"member {last!r} does not exist")
        del parent[last]
    elif isinstance(parent, list):
        if last == "-":
            raise JsonPatchError("'-' is not a valid index for remove")
        idx = _parse_index(last)
        if idx >= len(parent):
            raise JsonPatchError(f"array index {idx} out of range for remove")
        del parent[idx]
    else:
        raise JsonPatchError("parent of remove target is not a container")
    return document


def _replace(document: Any, path: str, value: Any) -> Any:
    if not parse_pointer(path):
        return value
    parent, last = _split_parent(document, path)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"member {last!r} does not exist")
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            raise JsonPatchError("'-' is not a valid index for replace")
        idx = _parse_index(last)
        if idx >= len(parent):
            raise JsonPatchError(f"array index {idx} out of range for replace")
        parent[idx] = value
    else:
        raise JsonPatchError("parent of replace target is not a container")
    return document


def _require(op: dict, key: str) -> Any:
    if key not in op:
        raise JsonPatchError(f"operation is missing required member {key!r}")
    return op[key]


def _apply_one(document: Any, op: dict) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("each patch operation must be an object")
    name = _require(op, "op")
    path = _require(op, "path")
    if name not in OPERATIONS:
        raise JsonPatchError(f"unknown operation {name!r}")

    if name == "add":
        return _add(document, path, copy.deepcopy(_require(op, "value")))
    if name == "replace":
        return _replace(document, path, copy.deepcopy(_require(op, "value")))
    if name == "remove":
        return _remove(document, path)
    if name == "test":
        actual = resolve_pointer(document, path)
        expected = _require(op, "value")
        if not _json_equal(actual, expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    # move and copy both need a source location.
    source = _require(op, "from")
    if not isinstance(source, str):
        raise JsonPatchError("'from' must be a string pointer")
    src_tokens = parse_pointer(source)
    if name == "copy":
        value = copy.deepcopy(resolve_pointer(document, source))
        return _add(document, path, value)

    # name == "move"
    dst_tokens = parse_pointer(path)
    if len(dst_tokens) > len(src_tokens) and dst_tokens[: len(src_tokens)] == src_tokens:
        raise JsonPatchError("cannot move a location into its own descendant")
    value = resolve_pointer(document, source)
    document = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Apply an RFC 6902 patch and return the patched copy.

    The input ``document`` and ``patch`` are never modified. If any operation
    fails, a :class:`JsonPatchError` is raised (with ``op_index`` set) and no
    partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            working = _apply_one(working, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}", op_index=index) from exc
    return working
