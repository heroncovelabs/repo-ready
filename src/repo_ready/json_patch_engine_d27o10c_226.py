"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

The public entry point is :func:`apply_patch`, which never mutates its inputs.
Patches are applied to a deep copy of the document; if any operation fails the
copy is discarded and the caller's document is left untouched (atomic rollback).
"""

from __future__ import annotations

import copy
from typing import Any

__all__ = [
    "JsonPatchError",
    "PointerError",
    "PatchTestFailed",
    "parse_pointer",
    "unescape_token",
    "escape_token",
    "get_value",
    "json_equal",
    "apply_patch",
]

_SUPPORTED_OPS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class JsonPatchError(Exception):
    """Base error for invalid patches or failed operations."""


class PointerError(JsonPatchError):
    """Raised for malformed JSON Pointers or pointers that do not resolve."""


class PatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match the target value."""


def escape_token(token: str) -> str:
    """Escape a reference token per RFC 6901 (``~`` -> ``~0``, ``/`` -> ``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token per RFC 6901 (``~1`` -> ``/``, then ``~0`` -> ``~``).

    Raises :class:`PointerError` for any ``~`` not followed by ``0`` or ``1``.
    """
    out = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in "01":
                raise PointerError(f"invalid escape sequence in token {token!r}")
            out.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` refers to the whole document and yields ``[]``. Any other pointer must
    start with ``/``.
    """
    if not isinstance(pointer, str):
        raise PointerError(f"JSON Pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PointerError(f"JSON Pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(part) for part in pointer[1:].split("/")]


def _is_index(token: str) -> bool:
    """RFC 6901 array index: ``0`` or a digit string without leading zeros."""
    if token == "0":
        return True
    return token.isdigit() and token.isascii() and not token.startswith("0")


def _array_index(container: list, token: str, pointer: str, allow_end: bool) -> int:
    if not _is_index(token):
        raise PointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise PointerError(f"array index {index} out of range in {pointer!r}")
    return index


def _resolve_step(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise PointerError(f"key {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        if token == "-":
            raise PointerError(f"'-' is not a valid existing index in {pointer!r}")
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise PointerError(f"cannot traverse into scalar at {token!r} in {pointer!r}")


def get_value(doc: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` refers to inside ``doc`` (no copy made)."""
    current = doc
    for token in parse_pointer(pointer):
        current = _resolve_step(current, token, pointer)
    return current


def json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality where booleans are distinct from numbers."""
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


def _parent_and_key(doc: Any, pointer: str) -> tuple[Any, str]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise PointerError("operation requires a non-root path")
    parent = doc
    for token in tokens[:-1]:
        parent = _resolve_step(parent, token, pointer)
    return parent, tokens[-1]


def _is_proper_prefix(prefix: str, pointer: str) -> bool:
    p = parse_pointer(prefix)
    q = parse_pointer(pointer)
    return len(p) < len(q) and q[: len(p)] == p


def _add(doc: Any, pointer: str, value: Any) -> Any:
    if not parse_pointer(pointer):
        return copy.deepcopy(value)
    parent, key = _parent_and_key(doc, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(parent, key, pointer, allow_end=True), value)
    else:
        raise PointerError(f"cannot add into scalar parent of {pointer!r}")
    return doc


def _get_existing(doc: Any, pointer: str) -> tuple[Any, str]:
    parent, key = _parent_and_key(doc, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise PointerError(f"key {key!r} not found in {pointer!r}")
    elif isinstance(parent, list):
        _array_index(parent, key, pointer, allow_end=False)
    else:
        raise PointerError(f"cannot address scalar parent of {pointer!r}")
    return parent, key


def _remove(doc: Any, pointer: str) -> tuple[Any, Any]:
    if not parse_pointer(pointer):
        raise PointerError("cannot remove the document root")
    parent, key = _get_existing(doc, pointer)
    if isinstance(parent, dict):
        removed = parent.pop(key)
    else:
        removed = parent.pop(int(key))
    return doc, removed


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    if not parse_pointer(pointer):
        return copy.deepcopy(value)
    parent, key = _get_existing(doc, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    else:
        parent[int(key)] = value
    return doc


def _required(op: dict, name: str, index: int) -> Any:
    if name not in op:
        raise JsonPatchError(f"operation {index} ({op.get('op')!r}) is missing '{name}'")
    return op[name]


def apply_patch(doc: Any, patch: list[dict]) -> Any:
    """Apply an RFC 6902 patch and return the patched document.

    The inputs are never mutated. Operations run against a deep copy, so if any
    operation fails the exception propagates and no partial result is returned
    (atomic rollback). Raises :class:`JsonPatchError` (or a subclass) on failure.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    work = copy.deepcopy(doc)
    for index, op in enumerate(patch):
        if not isinstance(op, dict):
            raise JsonPatchError(f"operation {index} must be an object")
        name = _required(op, "op", index)
        if name not in _SUPPORTED_OPS:
            raise JsonPatchError(f"operation {index} has unsupported op {name!r}")
        path = _required(op, "path", index)
        try:
            if name == "add":
                work = _add(work, path, copy.deepcopy(_required(op, "value", index)))
            elif name == "replace":
                work = _replace(work, path, copy.deepcopy(_required(op, "value", index)))
            elif name == "remove":
                work, _ = _remove(work, path)
            elif name in ("move", "copy"):
                source = _required(op, "from", index)
                parse_pointer(source)
                if name == "move":
                    if _is_proper_prefix(source, path):
                        raise PointerError(
                            f"cannot move {source!r} into its own descendant {path!r}"
                        )
                    work, value = _remove(work, source)
                else:
                    value = copy.deepcopy(get_value(work, source))
                work = _add(work, path, value)
            else:  # test
                expected = _required(op, "value", index)
                actual = get_value(work, path)
                if not json_equal(actual, expected):
                    raise PatchTestFailed(f"test failed at {path!r}")
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index} ({name}) failed: {exc}") from exc
    return work
