"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 JSON Pointers.

``apply_patch`` never mutates its inputs. It works on a deep copy of the
document and only returns that copy once every operation has succeeded, so any
failure leaves the caller's document exactly as it was (atomic rollback).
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
    "unescape_token",
    "parse_pointer",
    "resolve_pointer",
]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_OPS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class JsonPatchError(ValueError):
    """Raised for a malformed patch or an operation that cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised for a malformed JSON Pointer or one that cannot be resolved."""


def escape_token(token: str) -> str:
    """Escape a reference token per RFC 6901 (``~`` -> ``~0``, ``/`` -> ``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token; ``~1`` is decoded before ``~0``."""
    out = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in "01":
                raise JsonPointerError(f"invalid escape in token {token!r}")
            out.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens. ``""`` is the root."""
    if not isinstance(pointer, str):
        raise JsonPointerError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    # fullmatch, not match: "$" in match() also accepts a trailing newline.
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range")
    return index


def _get_child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"key {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), allow_end=False)]
    raise JsonPointerError(f"cannot traverse into scalar with token {token!r}")


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` within ``doc`` (does not copy)."""
    node = doc
    for token in parse_pointer(pointer):
        node = _get_child(node, token)
    return node


def _split_parent(pointer: str) -> tuple[list[str], str]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPointerError("the root pointer has no parent")
    return tokens[:-1], tokens[-1]


def _resolve_parent(doc: Any, parent_tokens: list[str]) -> Any:
    node = doc
    for token in parent_tokens:
        node = _get_child(node, token)
    return node


def _add(doc: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent_tokens, key = _split_parent(pointer)
    parent = _resolve_parent(doc, parent_tokens)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(key, len(parent), allow_end=True), value)
    else:
        raise JsonPointerError(f"cannot add into scalar at {pointer!r}")
    return doc


def _remove(doc: Any, pointer: str) -> Any:
    if pointer == "":
        raise JsonPatchError("cannot remove the document root")
    parent_tokens, key = _split_parent(pointer)
    parent = _resolve_parent(doc, parent_tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_array_index(key, len(parent), allow_end=False)]
    else:
        raise JsonPointerError(f"cannot remove from scalar at {pointer!r}")
    return doc


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent_tokens, key = _split_parent(pointer)
    parent = _resolve_parent(doc, parent_tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_array_index(key, len(parent), allow_end=False)] = value
    else:
        raise JsonPointerError(f"cannot replace inside scalar at {pointer!r}")
    return doc


def _json_equal(a: Any, b: Any) -> bool:
    """Equality where booleans never equal numbers (JSON semantics)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if type(a) is not type(b):
        return False
    return a == b


def _test(doc: Any, pointer: str, value: Any) -> Any:
    try:
        actual = resolve_pointer(doc, pointer)
    except JsonPointerError as exc:
        raise JsonPatchError(f"test failed: {exc}") from exc
    if not _json_equal(actual, value):
        raise JsonPatchError(f"test failed at {pointer!r}")
    return doc


def _check_not_into_descendant(src: str, dst: str) -> None:
    if dst != src and dst.startswith(src + "/"):
        raise JsonPatchError(f"cannot move or copy {src!r} into its own descendant {dst!r}")


def _require(op: dict, name: str) -> Any:
    if name not in op:
        raise JsonPatchError(f"operation missing required member {name!r}")
    return op[name]


def _apply_one(doc: Any, op: dict) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("each operation must be an object")
    name = _require(op, "op")
    if name not in _OPS:
        raise JsonPatchError(f"unknown operation {name!r}")
    path = _require(op, "path")
    if not isinstance(path, str):
        raise JsonPatchError("'path' must be a string")

    if name == "add":
        return _add(doc, path, copy.deepcopy(_require(op, "value")))
    if name == "replace":
        return _replace(doc, path, copy.deepcopy(_require(op, "value")))
    if name == "remove":
        return _remove(doc, path)
    if name == "test":
        return _test(doc, path, _require(op, "value"))

    src = _require(op, "from")
    if not isinstance(src, str):
        raise JsonPatchError("'from' must be a string")
    if name == "copy":
        value = copy.deepcopy(resolve_pointer(doc, src))
        return _add(doc, path, value)
    # move
    _check_not_into_descendant(src, path)
    if src == path:
        resolve_pointer(doc, src)  # must exist, otherwise a no-op
        return doc
    value = resolve_pointer(doc, src)
    doc = _remove(doc, src)
    return _add(doc, path, value)


def apply_patch(document: Any, patch: list) -> Any:
    """Apply an RFC 6902 ``patch`` to ``document`` and return the new document.

    The inputs are never modified. If any operation fails, a
    :class:`JsonPatchError` (or its subclass :class:`JsonPointerError`) is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for op in patch:
        working = _apply_one(working, op)
    return working
