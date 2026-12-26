"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

``apply_patch`` never mutates the caller's document.  Operations run against a
deep copy, so when any operation fails the copy is discarded and the original
document is left untouched (atomic rollback).

Errors are raised as :class:`JsonPatchError`; messages name the operation index
and the pointer but never echo document values.
"""

from __future__ import annotations

import copy
from typing import Any

__all__ = [
    "JsonPatchError",
    "parse_pointer",
    "escape_token",
    "unescape_token",
    "resolve_pointer",
    "apply_patch",
]

_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(Exception):
    """Raised for malformed pointers, malformed patches, or failed operations."""


def escape_token(token: str) -> str:
    """Escape a reference token per RFC 6901 (``~`` -> ``~0``, ``/`` -> ``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token; only ``~0`` and ``~1`` are valid escapes."""
    out: list[str] = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in "01":
                raise JsonPatchError("invalid '~' escape in JSON Pointer token")
            out.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: Any) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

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


def _is_index(token: str) -> bool:
    """RFC 6901 array index: digits only, no leading zeros unless exactly '0'."""
    if not token.isascii() or not token.isdigit():
        return False
    return token == "0" or not token.startswith("0")


def _json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality where booleans never equal numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return False


def _get_child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"path not found: {pointer!r}")
        return container[token]
    if isinstance(container, list):
        if not _is_index(token):
            raise JsonPatchError(f"invalid array index in path: {pointer!r}")
        idx = int(token)
        if idx >= len(container):
            raise JsonPatchError(f"array index out of range in path: {pointer!r}")
        return container[idx]
    raise JsonPatchError(f"path traverses a scalar: {pointer!r}")


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` refers to inside ``doc``."""
    node = doc
    for token in parse_pointer(pointer):
        node = _get_child(node, token, pointer)
    return node


def _parent_and_key(doc: Any, pointer: str) -> tuple[Any, str]:
    """Resolve the container holding the target of ``pointer`` (non-root)."""
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("operation requires a non-root path")
    node = doc
    for token in tokens[:-1]:
        node = _get_child(node, token, pointer)
    if not isinstance(node, (dict, list)):
        raise JsonPatchError(f"missing parent for path: {pointer!r}")
    return node, tokens[-1]


def _add(doc: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, key = _parent_and_key(doc, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    else:
        if key == "-":
            parent.append(value)
        elif _is_index(key) and int(key) <= len(parent):
            parent.insert(int(key), value)
        else:
            raise JsonPatchError(f"invalid array index for add: {pointer!r}")
    return doc


def _remove(doc: Any, pointer: str) -> Any:
    if pointer == "":
        raise JsonPatchError("cannot remove the document root")
    parent, key = _parent_and_key(doc, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path not found for remove: {pointer!r}")
        del parent[key]
    else:
        if not _is_index(key) or int(key) >= len(parent):
            raise JsonPatchError(f"invalid array index for remove: {pointer!r}")
        del parent[int(key)]
    return doc


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, key = _parent_and_key(doc, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path not found for replace: {pointer!r}")
        parent[key] = value
    else:
        if not _is_index(key) or int(key) >= len(parent):
            raise JsonPatchError(f"invalid array index for replace: {pointer!r}")
        parent[int(key)] = value
    return doc


def _is_proper_prefix(prefix: list[str], tokens: list[str]) -> bool:
    return len(prefix) < len(tokens) and tokens[: len(prefix)] == prefix


def _require_field(op: dict[str, Any], name: str, index: int) -> Any:
    if name not in op:
        raise JsonPatchError(f"operation {index} is missing '{name}'")
    return op[name]


def _apply_one(doc: Any, op: Any, index: int) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    kind = _require_field(op, "op", index)
    if kind not in _OPS:
        raise JsonPatchError(f"operation {index} has unknown op {kind!r}")
    path = _require_field(op, "path", index)
    try:
        if kind == "add":
            return _add(doc, path, _require_field(op, "value", index))
        if kind == "replace":
            return _replace(doc, path, _require_field(op, "value", index))
        if kind == "remove":
            return _remove(doc, path)
        if kind in ("move", "copy"):
            src = _require_field(op, "from", index)
            src_tokens = parse_pointer(src)
            dst_tokens = parse_pointer(path)
            if kind == "move" and _is_proper_prefix(src_tokens, dst_tokens):
                    raise JsonPatchError(
                    "cannot move a path into its own descendant"
                )
            value = copy.deepcopy(resolve_pointer(doc, src))
            if kind == "move":
                if src_tokens == dst_tokens:
                    return doc
                doc = _remove(doc, src)
            return _add(doc, path, value)
        # test
        expected = _require_field(op, "value", index)
        actual = resolve_pointer(doc, path)
        if not _json_equal(actual, expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return doc
    except JsonPatchError as exc:
        raise JsonPatchError(f"operation {index} ({kind}) failed: {exc}") from None


def apply_patch(doc: Any, patch: Any) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input ``doc`` is never modified.  If any operation fails, a
    :class:`JsonPatchError` is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(doc)
    for index, op in enumerate(patch):
        working = _apply_one(working, op, index)
    return working
