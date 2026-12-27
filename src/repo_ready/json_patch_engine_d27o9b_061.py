"""RFC 6902 JSON Patch applier with JSON Pointer (RFC 6901) validation.

``apply_patch(doc, patch)`` applies a list of JSON Patch operations and
returns a *new* document; the caller's ``doc`` is never mutated.  Operations
run against a private deep copy, so any failure raises
:class:`JsonPatchError` and the partially-applied state is discarded
(atomic rollback).

Supported operations: ``add``, ``remove``, ``replace``, ``move``, ``copy``
and ``test``.  ``test`` compares JSON values strictly: ``true`` is not equal
to ``1`` and ``1`` equals ``1.0``.

Pointers are validated: a non-empty pointer must start with ``/``, ``~`` may
only appear as ``~0`` or ``~1``, array indices must be canonical non-negative
integers (no leading zeros, no signs) that are in range, and ``-`` is only
valid as an ``add`` target past the end of an array.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Iterable, Sequence

__all__ = [
    "JsonPatchError",
    "PointerError",
    "PatchOperationError",
    "PatchTestFailed",
    "parse_pointer",
    "resolve_pointer",
    "json_equal",
    "apply_patch",
]

_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(Exception):
    """Base class for all JSON Patch / Pointer failures."""


class PointerError(JsonPatchError):
    """A JSON Pointer is syntactically invalid or does not resolve."""


class PatchOperationError(JsonPatchError):
    """A patch operation is malformed or cannot be applied."""


class PatchTestFailed(JsonPatchError):
    """A ``test`` operation compared unequal values."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise PointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        tokens.append(_unescape(raw, pointer))
    return tokens


def _unescape(raw: str, pointer: str) -> str:
    out = []
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch == "~":
            nxt = raw[i + 1] if i + 1 < len(raw) else ""
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise PointerError(f"invalid '~' escape in pointer {pointer!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _index(token: str, container: Sequence[Any], pointer: str, *, allow_end: bool = False) -> int:
    if not _INDEX_RE.match(token):
        raise PointerError(f"invalid array index {token!r} in pointer {pointer!r}")
    idx = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if idx > limit:
        raise PointerError(f"array index {idx} out of range in pointer {pointer!r}")
    return idx


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise PointerError(f"key {token!r} not found in pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        if token == "-":
            raise PointerError(f"'-' cannot be dereferenced in pointer {pointer!r}")
        return container[_index(token, container, pointer)]
    raise PointerError(f"cannot traverse scalar with token {token!r} in pointer {pointer!r}")


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value addressed by ``pointer`` (a reference, not a copy)."""
    node = doc
    for token in parse_pointer(pointer):
        node = _child(node, token, pointer)
    return node


def json_equal(a: Any, b: Any) -> bool:
    """Strict JSON equality: booleans never equal numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    return False


def _parent_and_key(root: Any, tokens: list[str], pointer: str) -> tuple[Any, str]:
    parent = root
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    return parent, tokens[-1]


def _add(root: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent, key = _parent_and_key(root, tokens, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_index(key, parent, pointer, allow_end=True), value)
    else:
        raise PointerError(f"cannot add into scalar at pointer {pointer!r}")
    return root


def _remove(root: Any, pointer: str) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise PatchOperationError("cannot remove the document root")
    parent, key = _parent_and_key(root, tokens, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise PointerError(f"key {key!r} not found in pointer {pointer!r}")
        del parent[key]
    elif isinstance(parent, list):
        if key == "-":
            raise PointerError(f"'-' cannot be used for remove in pointer {pointer!r}")
        del parent[_index(key, parent, pointer)]
    else:
        raise PointerError(f"cannot remove from scalar at pointer {pointer!r}")
    return root


def _replace(root: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent, key = _parent_and_key(root, tokens, pointer)
    resolve_pointer(root, pointer)  # target must exist
    if isinstance(parent, dict):
        parent[key] = value
    else:
        parent[_index(key, parent, pointer)] = value
    return root


def _require(op: dict, field: str) -> Any:
    if field not in op:
        raise PatchOperationError(f"'{op.get('op')}' operation requires '{field}'")
    return op[field]


def _check_op(op: Any, index: int) -> None:
    if not isinstance(op, dict):
        raise PatchOperationError(f"operation {index} is not an object")
    name = op.get("op")
    if name not in _OPS:
        raise PatchOperationError(f"operation {index} has unknown op {name!r}")
    if not isinstance(op.get("path"), str):
        raise PatchOperationError(f"operation {index} requires a string 'path'")
    if name in ("move", "copy") and not isinstance(op.get("from"), str):
        raise PatchOperationError(f"operation {index} requires a string 'from'")


def _apply_one(root: Any, op: dict) -> Any:
    name = op["op"]
    path = op["path"]
    if name == "add":
        return _add(root, path, copy.deepcopy(_require(op, "value")))
    if name == "replace":
        return _replace(root, path, copy.deepcopy(_require(op, "value")))
    if name == "remove":
        return _remove(root, path)
    if name == "copy":
        value = copy.deepcopy(resolve_pointer(root, op["from"]))
        return _add(root, path, value)
    if name == "move":
        src = op["from"]
        src_tokens = parse_pointer(src)
        dst_tokens = parse_pointer(path)
        if len(dst_tokens) > len(src_tokens) and dst_tokens[: len(src_tokens)] == src_tokens:
            raise PatchOperationError(
                f"cannot move {src!r} into its own descendant {path!r}"
            )
        if src_tokens == dst_tokens:
            resolve_pointer(root, src)  # validate existence only
            return root
        value = resolve_pointer(root, src)
        root = _remove(root, src)
        return _add(root, path, value)
    if name == "test":
        expected = _require(op, "value")
        actual = resolve_pointer(root, path)
        if not json_equal(actual, expected):
            raise PatchTestFailed(f"test failed at pointer {path!r}")
        return root
    raise PatchOperationError(f"unknown op {name!r}")  # pragma: no cover


def apply_patch(doc: Any, patch: Iterable[dict]) -> Any:
    """Apply RFC 6902 ``patch`` to ``doc`` and return the resulting document.

    The input ``doc`` and the operations are not mutated.  If any operation
    fails, :class:`JsonPatchError` is raised and no partial result escapes.
    """
    if not isinstance(patch, (list, tuple)):
        raise PatchOperationError("patch must be a list of operations")
    working = copy.deepcopy(doc)
    for index, op in enumerate(patch):
        _check_op(op, index)
        try:
            working = _apply_one(working, op)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index} ({op['op']}) failed: {exc}") from exc
    return working
