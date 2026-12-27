"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

``apply_patch`` applies a list of patch operations (``add``, ``remove``,
``replace``, ``move``, ``copy``, ``test``) to a deep copy of the document.
Operations run in order against that working copy, so any failure raises
:class:`JsonPatchError` and the caller's document is left untouched (atomic
rollback).  On success the new document is returned.

``parse_pointer`` / ``resolve_pointer`` implement RFC 6901 unescaping
(``~1`` -> ``/``, ``~0`` -> ``~``) and traversal over dicts and lists without
mutating the input.  Only the standard library is used.
"""

from __future__ import annotations

import copy
from typing import Any

__all__ = [
    "JsonPatchError",
    "PointerError",
    "PatchTestFailed",
    "apply_patch",
    "json_equal",
    "parse_pointer",
    "resolve_pointer",
    "escape_token",
    "unescape_token",
]

_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(Exception):
    """Raised when a patch cannot be applied. The input document is never changed."""


class PointerError(JsonPatchError):
    """Raised for a malformed JSON Pointer or one that does not resolve."""


class PatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation finds a value that differs from the expected one."""


def escape_token(token: str) -> str:
    """Escape a reference token for use in a JSON Pointer (``~`` -> ``~0``, ``/`` -> ``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a JSON Pointer reference token. ``~1`` is decoded before ``~0``.

    Any ``~`` that is not followed by ``0`` or ``1`` is malformed.
    """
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
                raise PointerError(f"invalid escape '~{nxt}' in token {token!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    ``""`` denotes the whole document and yields ``[]``. Any other pointer must
    start with ``/``.
    """
    if not isinstance(pointer, str):
        raise PointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PointerError(f"pointer {pointer!r} must be empty or start with '/'")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _is_index(token: str) -> bool:
    """RFC 6901 array index: ``0`` or a non-zero digit followed by digits (no sign, no leading zeros)."""
    if token == "0":
        return True
    return token.isascii() and token.isdigit() and token[0] != "0"


def _list_index(token: str, length: int, pointer: str, *, allow_end: bool = False) -> int:
    if token == "-" and allow_end:
        return length
    if not _is_index(token):
        raise PointerError(f"invalid array index {token!r} in pointer {pointer!r}")
    idx = int(token)
    limit = length if allow_end else length - 1
    if idx > limit:
        raise PointerError(f"array index {idx} out of range in pointer {pointer!r}")
    return idx


def _container_get(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise PointerError(f"key {token!r} not found in pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_list_index(token, len(container), pointer)]
    raise PointerError(f"cannot traverse into scalar in pointer {pointer!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` refers to. The document is not modified."""
    node = document
    for token in parse_pointer(pointer):
        node = _container_get(node, token, pointer)
    return node


def json_equal(a: Any, b: Any) -> bool:
    """JSON value equality: booleans never equal numbers (``True != 1``), and object key order is ignored."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(json_equal(a[k], b[k]) for k in a)
        )
    if isinstance(a, list):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and all(json_equal(x, y) for x, y in zip(a, b))
        )
    return a == b


def _parent_and_key(document: Any, tokens: list[str], pointer: str) -> tuple[Any, str]:
    """Resolve all but the last token; return (parent container, last token)."""
    parent = document
    for token in tokens[:-1]:
        parent = _container_get(parent, token, pointer)
    return parent, tokens[-1]


def _add(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent, key = _parent_and_key(doc, tokens, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_list_index(key, len(parent), pointer, allow_end=True), value)
    else:
        raise PointerError(f"cannot add into scalar in pointer {pointer!r}")
    return doc


def _remove(doc: Any, pointer: str) -> tuple[Any, Any]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent, key = _parent_and_key(doc, tokens, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise PointerError(f"key {key!r} not found in pointer {pointer!r}")
        return doc, parent.pop(key)
    if isinstance(parent, list):
        return doc, parent.pop(_list_index(key, len(parent), pointer))
    raise PointerError(f"cannot remove from scalar in pointer {pointer!r}")


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent, key = _parent_and_key(doc, tokens, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise PointerError(f"key {key!r} not found in pointer {pointer!r}")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_list_index(key, len(parent), pointer)] = value
    else:
        raise PointerError(f"cannot replace inside scalar in pointer {pointer!r}")
    return doc


def _require(op: dict, name: str, index: int) -> Any:
    if name not in op:
        raise JsonPatchError(f"operation {index} ({op.get('op')!r}) is missing '{name}'")
    return op[name]


def _is_proper_prefix(prefix: list[str], full: list[str]) -> bool:
    return len(prefix) < len(full) and full[: len(prefix)] == prefix


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Apply an RFC 6902 patch and return the resulting document.

    The input ``document`` is deep-copied first and never mutated. If any
    operation fails, :class:`JsonPatchError` (or a subclass) is raised and no
    partial result is returned, so the caller's data is unchanged.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")

    work = copy.deepcopy(document)
    for index, op in enumerate(patch):
        if not isinstance(op, dict):
            raise JsonPatchError(f"operation {index} must be an object")
        kind = op.get("op")
        if kind not in _OPS:
            raise JsonPatchError(f"operation {index} has unsupported op {kind!r}")
        path = _require(op, "path", index)
        if not isinstance(path, str):
            raise PointerError(f"operation {index} path must be a string")

        if kind == "add":
            work = _add(work, path, copy.deepcopy(_require(op, "value", index)))
        elif kind == "replace":
            work = _replace(work, path, copy.deepcopy(_require(op, "value", index)))
        elif kind == "remove":
            work, _ = _remove(work, path)
        elif kind == "test":
            expected = _require(op, "value", index)
            actual = resolve_pointer(work, path)
            if not json_equal(actual, expected):
                raise PatchTestFailed(f"test failed at {path!r}: value differs from expected")
        elif kind in ("move", "copy"):
            source = _require(op, "from", index)
            if not isinstance(source, str):
                raise PointerError(f"operation {index} 'from' must be a string")
            src_tokens = parse_pointer(source)
            dst_tokens = parse_pointer(path)
            if kind == "move":
                if _is_proper_prefix(src_tokens, dst_tokens):
                    raise JsonPatchError(
                        f"cannot move {source!r} into its own descendant {path!r}"
                    )
                work, value = _remove(work, source)
            else:
                value = copy.deepcopy(resolve_pointer(work, source))
            work = _add(work, path, value)
    return work
