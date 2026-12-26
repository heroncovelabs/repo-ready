"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

``apply_patch(document, patch)`` returns a new document with every operation
applied in order.  The caller's ``document`` and ``patch`` are never mutated:
work happens on a deep copy, so any failure raises ``JsonPatchError`` and no
partial result escapes (atomic rollback).

JSON Pointer helpers:

- ``parse_pointer`` validates syntax and returns unescaped reference tokens
  (``~1`` -> ``/``, ``~0`` -> ``~``; any other ``~`` sequence is invalid).
- ``resolve_pointer`` traverses dicts and lists without mutating anything.
- ``escape_token`` is the inverse of token unescaping.

Array indices must be ``"0"`` or a decimal without leading zeros; ``"-"`` is
only meaningful as the target of ``add``.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "JsonPatchError",
    "apply_patch",
    "escape_token",
    "parse_pointer",
    "resolve_pointer",
    "unescape_token",
]

_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised for any invalid pointer, malformed operation, or failed test."""


def escape_token(token: str) -> str:
    """Escape a raw reference token for use in a JSON Pointer."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape one reference token (``~1`` first, then ``~0``, per RFC 6901)."""
    if _BAD_ESCAPE_RE.search(token):
        raise JsonPatchError(f"invalid escape sequence in pointer token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of ``pointer``.

    The empty string refers to the whole document and yields ``[]``.  Any
    non-empty pointer must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"JSON Pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(t) for t in pointer[1:].split("/")]


def _array_index(token: str, length: int, *, allow_end: bool = False) -> int:
    if not _INDEX_RE.match(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range for length {length}")
    return index


def _step(container: Any, token: str, *, pointer: str) -> Any:
    """Return the child of ``container`` named by ``token`` (read-only)."""
    if isinstance(container, Mapping):
        if token not in container:
            raise JsonPatchError(f"key {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container))]
    raise JsonPatchError(f"cannot traverse into scalar at {pointer!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` refers to inside ``document``."""
    current = document
    for token in parse_pointer(pointer):
        current = _step(current, token, pointer=pointer)
    return current


def _json_equal(a: Any, b: Any) -> bool:
    """JSON equality: booleans never equal numbers (Python ``True == 1``)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (Mapping, list)) or isinstance(b, (Mapping, list)):
        return False
    return a == b


def _parent_and_token(document: Any, tokens: list[str], pointer: str) -> tuple[Any, str]:
    parent = document
    for token in tokens[:-1]:
        parent = _step(parent, token, pointer=pointer)
    return parent, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent, token = _parent_and_token(document, tokens, pointer)
    if isinstance(parent, Mapping):
        parent[token] = value
    elif isinstance(parent, list):
        if token == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(token, len(parent), allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add into scalar at {pointer!r}")
    return document


def _remove(document: Any, pointer: str) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent, token = _parent_and_token(document, tokens, pointer)
    if isinstance(parent, Mapping):
        if token not in parent:
            raise JsonPatchError(f"key {token!r} not found in {pointer!r}")
        del parent[token]
    elif isinstance(parent, list):
        del parent[_array_index(token, len(parent))]
    else:
        raise JsonPatchError(f"cannot remove from scalar at {pointer!r}")
    return document


def _replace(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    resolve_pointer(document, pointer)  # target must exist
    parent, token = _parent_and_token(document, tokens, pointer)
    if isinstance(parent, list):
        parent[_array_index(token, len(parent))] = value
    else:
        parent[token] = value
    return document


def _is_proper_prefix(prefix: list[str], tokens: list[str]) -> bool:
    return len(prefix) < len(tokens) and tokens[: len(prefix)] == prefix


def _apply_one(document: Any, op: Mapping[str, Any]) -> Any:
    if not isinstance(op, Mapping):
        raise JsonPatchError("each operation must be an object")
    name = op.get("op")
    if not isinstance(name, str):
        raise JsonPatchError("operation is missing a string 'op' member")
    if "path" not in op:
        raise JsonPatchError(f"operation {name!r} is missing 'path'")
    path = op["path"]

    if name in ("add", "replace", "test"):
        if "value" not in op:
            raise JsonPatchError(f"operation {name!r} is missing 'value'")
        value = copy.deepcopy(op["value"])
        if name == "add":
            return _add(document, path, value)
        if name == "replace":
            return _replace(document, path, value)
        target = resolve_pointer(document, path)
        if not _json_equal(target, value):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    if name in ("remove",):
        return _remove(document, path)

    if name in ("move", "copy"):
        if "from" not in op:
            raise JsonPatchError(f"operation {name!r} is missing 'from'")
        source = op["from"]
        parse_pointer(path)
        value = copy.deepcopy(resolve_pointer(document, source))
        if name == "copy":
            return _add(document, path, value)
        if _is_proper_prefix(parse_pointer(source), parse_pointer(path)):
            raise JsonPatchError(
                f"cannot move {source!r} into its own descendant {path!r}"
            )
        document = _remove(document, source)
        return _add(document, path, value)

    raise JsonPatchError(f"unknown operation {name!r}")


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply an RFC 6902 ``patch`` to ``document`` atomically.

    Returns the patched document.  Inputs are not mutated.  If any operation
    fails, ``JsonPatchError`` is raised and no result is produced.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            working = _apply_one(working, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return working
