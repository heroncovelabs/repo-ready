"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

The public entry point is :func:`apply_patch`, which never mutates its inputs.
The patch is applied to a deep copy of the document; if any operation fails the
copy is discarded, so the caller either receives the fully patched document or
an exception (atomic rollback).
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "PointerError",
    "parse_pointer",
    "unescape_token",
    "escape_token",
    "resolve_pointer",
    "apply_patch",
]

_ARRAY_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_VALID_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(Exception):
    """Raised when a patch cannot be applied. The input document is untouched."""


class PointerError(JsonPatchError):
    """Raised for malformed JSON Pointers or pointers that cannot be resolved."""


def escape_token(token: str) -> str:
    """Escape a reference token per RFC 6901 (``~`` -> ``~0``, ``/`` -> ``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token per RFC 6901 (``~1`` -> ``/``, then ``~0`` -> ``~``)."""
    i = 0
    out: list[str] = []
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in ("0", "1"):
                raise PointerError(f"invalid escape sequence in token {token!r}")
            out.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: Any) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` denotes the whole document and yields ``[]``. Any non-empty pointer
    must begin with ``/``.
    """
    if not isinstance(pointer, str):
        raise PointerError(f"JSON Pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PointerError(f"JSON Pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _array_index(token: str, length: int, allow_end: bool = False) -> int:
    """Validate an array index token. ``-`` is only meaningful when ``allow_end``."""
    if allow_end and token == "-":
        return length
    if not _ARRAY_INDEX_RE.match(token):
        raise PointerError(f"invalid array index {token!r}")
    index = int(token)
    upper = length if allow_end else length - 1
    if index > upper:
        raise PointerError(f"array index {index} out of range (length {length})")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise PointerError(f"key {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container))]
    raise PointerError(f"cannot descend into {type(container).__name__} with {token!r}")


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value referenced by ``pointer`` within ``doc`` (not copied)."""
    node = doc
    for token in parse_pointer(pointer):
        node = _child(node, token)
    return node


def _json_equal(a: Any, b: Any) -> bool:
    """Strict JSON equality: booleans never equal numbers, and object key order is ignored."""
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


def _split_parent(pointer: str) -> tuple[list[str], str]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise PointerError("operation requires a non-root path")
    return tokens[:-1], tokens[-1]


def _walk(doc: Any, tokens: list[str]) -> Any:
    node = doc
    for token in tokens:
        node = _child(node, token)
    return node


def _add(doc: Any, path: str, value: Any) -> Any:
    if path == "":
        return value
    parent_tokens, key = _split_parent(path)
    parent = _walk(doc, parent_tokens)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(key, len(parent), allow_end=True), value)
    else:
        raise PointerError(f"cannot add into {type(parent).__name__}")
    return doc


def _remove(doc: Any, path: str) -> tuple[Any, Any]:
    if path == "":
        raise PointerError("cannot remove the document root")
    parent_tokens, key = _split_parent(path)
    parent = _walk(doc, parent_tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise PointerError(f"key {key!r} not found")
        return doc, parent.pop(key)
    if isinstance(parent, list):
        index = _array_index(key, len(parent))
        return doc, parent.pop(index)
    raise PointerError(f"cannot remove from {type(parent).__name__}")


def _replace(doc: Any, path: str, value: Any) -> Any:
    if path == "":
        return value
    parent_tokens, key = _split_parent(path)
    parent = _walk(doc, parent_tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise PointerError(f"key {key!r} not found")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_array_index(key, len(parent))] = value
    else:
        raise PointerError(f"cannot replace inside {type(parent).__name__}")
    return doc


def _check_not_descendant(src: str, dst: str) -> None:
    """Reject moving/copying a location into its own descendant (proper prefix)."""
    src_tokens = parse_pointer(src)
    dst_tokens = parse_pointer(dst)
    if len(dst_tokens) > len(src_tokens) and dst_tokens[: len(src_tokens)] == src_tokens:
        raise PointerError(f"cannot move {src!r} into its own descendant {dst!r}")


def _require_str(op: dict[str, Any], field: str) -> str:
    if field not in op:
        raise JsonPatchError(f"operation missing required member {field!r}")
    value = op[field]
    if not isinstance(value, str):
        raise JsonPatchError(f"operation member {field!r} must be a string")
    return value


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("each patch operation must be an object")
    name = op.get("op")
    if name not in _VALID_OPS:
        raise JsonPatchError(f"unknown or missing op {name!r}")
    path = _require_str(op, "path")

    if name == "add":
        if "value" not in op:
            raise JsonPatchError("'add' operation requires 'value'")
        return _add(doc, path, copy.deepcopy(op["value"]))
    if name == "replace":
        if "value" not in op:
            raise JsonPatchError("'replace' operation requires 'value'")
        return _replace(doc, path, copy.deepcopy(op["value"]))
    if name == "remove":
        doc, _ = _remove(doc, path)
        return doc
    if name in ("move", "copy"):
        src = _require_str(op, "from")
        if name == "move":
            _check_not_descendant(src, path)
            doc, value = _remove(doc, src)
            return _add(doc, path, value)
        value = copy.deepcopy(resolve_pointer(doc, src))
        return _add(doc, path, value)
    # name == "test"
    if "value" not in op:
        raise JsonPatchError("'test' operation requires 'value'")
    actual = resolve_pointer(doc, path)
    if not _json_equal(actual, op["value"]):
        raise JsonPatchError(f"test failed at {path!r}")
    return doc


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input ``document`` and ``patch`` are never mutated. Operations run in
    order on a deep copy; on any failure a :class:`JsonPatchError` is raised and
    no partial result is returned, so the caller's data is unchanged.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            working = _apply_one(working, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return working
