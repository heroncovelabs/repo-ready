"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

The public entry point is :func:`apply_patch`, which never mutates its
inputs: it works on a deep copy and returns the patched document, so any
failure leaves the caller's document untouched (atomic rollback).
"""

from __future__ import annotations

import copy
import re
from typing import Any, Iterable

__all__ = [
    "PatchError",
    "PointerError",
    "unescape_token",
    "escape_token",
    "parse_pointer",
    "resolve_pointer",
    "apply_patch",
]

SUPPORTED_OPS = ("add", "remove", "replace", "move", "copy", "test")
_ARRAY_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")


class PointerError(ValueError):
    """Raised for malformed JSON Pointers or pointers that do not resolve."""


class PatchError(ValueError):
    """Raised for malformed patches or operations that cannot be applied."""


def escape_token(token: str) -> str:
    """Escape a reference token per RFC 6901 (``~`` -> ``~0``, ``/`` -> ``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token per RFC 6901.

    ``~1`` is decoded to ``/`` before ``~0`` is decoded to ``~``, so that the
    sequence ``~01`` correctly decodes to ``~1``. Any ``~`` not followed by
    ``0`` or ``1`` is invalid.
    """
    out = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in "01":
                raise PointerError(f"invalid escape in reference token {token!r}")
            out.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    The empty string refers to the whole document and yields ``[]``.
    Any other pointer must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise PointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _array_index(container: list, token: str, *, allow_end: bool = False) -> int:
    """Validate ``token`` as an array index into ``container``."""
    if token == "-":
        if allow_end:
            return len(container)
        raise PointerError("'-' index is only valid for add operations")
    if not _ARRAY_INDEX_RE.match(token):
        raise PointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise PointerError(f"array index {index} out of range")
    return index


def _step(container: Any, token: str, pointer: str) -> Any:
    """Return the child of ``container`` addressed by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise PointerError(f"key {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token)]
    raise PointerError(f"cannot traverse into scalar at {pointer!r}")


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value addressed by ``pointer`` within ``doc`` (not copied)."""
    current = doc
    walked = ""
    for token in parse_pointer(pointer):
        walked += "/" + escape_token(token)
        current = _step(current, token, walked)
    return current


def _split_parent(pointer: str) -> tuple[list[str], str]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise PointerError("pointer refers to the whole document")
    return tokens[:-1], tokens[-1]


def _resolve_parent(doc: Any, parent_tokens: Iterable[str], pointer: str) -> Any:
    current = doc
    walked = ""
    for token in parent_tokens:
        walked += "/" + escape_token(token)
        current = _step(current, token, walked)
    return current


def _add(doc: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent_tokens, last = _split_parent(pointer)
    parent = _resolve_parent(doc, parent_tokens, pointer)
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, last, allow_end=True), value)
    else:
        raise PointerError(f"parent of {pointer!r} is a scalar")
    return doc


def _remove(doc: Any, pointer: str) -> Any:
    if pointer == "":
        raise PatchError("cannot remove the whole document")
    parent_tokens, last = _split_parent(pointer)
    parent = _resolve_parent(doc, parent_tokens, pointer)
    if isinstance(parent, dict):
        if last not in parent:
            raise PointerError(f"key {last!r} not found in {pointer!r}")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_array_index(parent, last)]
    else:
        raise PointerError(f"parent of {pointer!r} is a scalar")
    return doc


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent_tokens, last = _split_parent(pointer)
    parent = _resolve_parent(doc, parent_tokens, pointer)
    if isinstance(parent, dict):
        if last not in parent:
            raise PointerError(f"key {last!r} not found in {pointer!r}")
        parent[last] = value
    elif isinstance(parent, list):
        parent[_array_index(parent, last)] = value
    else:
        raise PointerError(f"parent of {pointer!r} is a scalar")
    return doc


def _strict_equal(a: Any, b: Any) -> bool:
    """JSON equality where booleans never equal numbers (1 != true)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return a == b


def _get_from(op: dict, key: str) -> str:
    if key not in op:
        raise PatchError(f"'{op.get('op')}' operation requires '{key}'")
    value = op[key]
    if not isinstance(value, str):
        raise PatchError(f"'{key}' must be a string")
    return value


def _apply_one(doc: Any, op: Any, index: int) -> Any:
    if not isinstance(op, dict):
        raise PatchError(f"operation {index} is not an object")
    name = op.get("op")
    if name not in SUPPORTED_OPS:
        raise PatchError(f"operation {index} has unsupported op {name!r}")
    if "path" not in op:
        raise PatchError(f"operation {index} ({name}) requires 'path'")
    path = op["path"]
    if not isinstance(path, str):
        raise PatchError(f"operation {index} 'path' must be a string")

    try:
        if name == "add":
            if "value" not in op:
                raise PatchError("'add' operation requires 'value'")
            return _add(doc, path, copy.deepcopy(op["value"]))
        if name == "remove":
            return _remove(doc, path)
        if name == "replace":
            if "value" not in op:
                raise PatchError("'replace' operation requires 'value'")
            return _replace(doc, path, copy.deepcopy(op["value"]))
        if name in ("move", "copy"):
            source = _get_from(op, "from")
            if name == "move" and path != source and path.startswith(source + "/"):
                raise PatchError(
                    f"cannot move {source!r} into its own descendant {path!r}"
                )
            value = copy.deepcopy(resolve_pointer(doc, source))
            if name == "move":
                if source == "":
                    raise PatchError("cannot move the whole document")
                doc = _remove(doc, source)
            return _add(doc, path, value)
        # name == "test"
        if "value" not in op:
            raise PatchError("'test' operation requires 'value'")
        actual = resolve_pointer(doc, path)
        if not _strict_equal(actual, op["value"]):
            raise PatchError(f"test failed at {path!r}")
        return doc
    except PatchError:
        raise
    except PointerError as exc:
        raise PatchError(f"operation {index} ({name}) failed: {exc}") from exc


def apply_patch(doc: Any, patch: Any) -> Any:
    """Apply an RFC 6902 ``patch`` (list of operations) to ``doc``.

    Returns a new document; ``doc`` and ``patch`` are not mutated. If any
    operation fails, :class:`PatchError` is raised and no result is returned,
    so the caller's document is unchanged (atomic rollback).
    """
    if not isinstance(patch, list):
        raise PatchError("patch must be a list of operations")
    working = copy.deepcopy(doc)
    for index, op in enumerate(patch):
        working = _apply_one(working, op, index)
    return working
