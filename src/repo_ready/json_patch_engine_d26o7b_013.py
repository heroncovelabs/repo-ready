"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

Public API:

- ``parse_pointer(pointer)`` -> tuple of unescaped reference tokens (RFC 6901).
- ``apply_patch(document, patch)`` -> new document with all operations applied.

``apply_patch`` never mutates its inputs. Operations run against a deep copy;
if any operation fails the copy is discarded and the caller's document is left
untouched (atomic rollback). Errors are subclasses of ``JsonPatchError``.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "PointerError",
    "PatchValidationError",
    "PatchOperationError",
    "PatchTestFailed",
    "parse_pointer",
    "apply_patch",
]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_TILDE = re.compile(r"~(?![01])")
_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class JsonPatchError(Exception):
    """Base class for all JSON Patch and JSON Pointer errors."""


class PointerError(JsonPatchError):
    """A JSON Pointer string is syntactically invalid."""


class PatchValidationError(JsonPatchError):
    """The patch document itself is malformed (wrong shape, unknown op, missing member)."""


class PatchOperationError(JsonPatchError):
    """An operation cannot be applied (missing path, bad index, illegal move, ...)."""


class PatchTestFailed(JsonPatchError):
    """A ``test`` operation compared unequal values."""


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    ``""`` addresses the whole document and yields ``()``. Every other pointer
    must begin with ``/``. ``~1`` decodes to ``/`` and ``~0`` to ``~``; any other
    use of ``~`` is an error.
    """
    if not isinstance(pointer, str):
        raise PointerError(f"JSON Pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise PointerError(f"JSON Pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_TILDE.search(raw):
            raise PointerError(f"invalid escape sequence in JSON Pointer token {raw!r}")
        # Order matters: ~1 must be decoded before ~0 (RFC 6901 section 4).
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def _index(token: str, length: int, allow_end: bool) -> int:
    """Resolve an array reference token to an index.

    ``-`` is only meaningful when ``allow_end`` is true and denotes ``length``.
    Otherwise the token must be a canonical non-negative integer (no sign, no
    leading zeros) that is ``< length`` (or ``<= length`` when ``allow_end``).
    """
    if token == "-":
        if allow_end:
            return length
        raise PatchOperationError("'-' array index is only valid for add")
    if not _ARRAY_INDEX.fullmatch(token):
        raise PointerError(f"invalid array index {token!r}")
    idx = int(token)
    limit = length if allow_end else length - 1
    if idx > limit:
        raise PatchOperationError(f"array index {idx} out of range for length {length}")
    return idx


def _get(doc: Any, tokens: tuple[str, ...]) -> Any:
    cur = doc
    for tok in tokens:
        if isinstance(cur, dict):
            if tok not in cur:
                raise PatchOperationError(f"path not found: missing key {tok!r}")
            cur = cur[tok]
        elif isinstance(cur, list):
            cur = cur[_index(tok, len(cur), allow_end=False)]
        else:
            raise PatchOperationError(f"cannot traverse into scalar at {tok!r}")
    return cur


def _json_equal(a: Any, b: Any) -> bool:
    """Equality under JSON semantics: booleans are not numbers, arrays/objects are structural."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return a == b


def _add(doc: Any, tokens: tuple[str, ...], value: Any) -> Any:
    """Add ``value`` at ``tokens`` in the (mutable, working) ``doc``; return new root."""
    if not tokens:
        return value
    parent = _get(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_index(last, len(parent), allow_end=True), value)
    else:
        raise PatchOperationError("add parent is a scalar")
    return doc


def _remove(doc: Any, tokens: tuple[str, ...]) -> Any:
    """Remove the member at ``tokens`` from ``doc``; return new root."""
    if not tokens:
        raise PatchOperationError("cannot remove the document root")
    parent = _get(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PatchOperationError(f"remove target missing key {last!r}")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_index(last, len(parent), allow_end=False)]
    else:
        raise PatchOperationError("remove parent is a scalar")
    return doc


def _replace(doc: Any, tokens: tuple[str, ...], value: Any) -> Any:
    if not tokens:
        return value
    _get(doc, tokens)  # target must already exist
    parent = _get(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    else:
        parent[_index(last, len(parent), allow_end=False)] = value
    return doc


def _require(op: dict, member: str) -> Any:
    if member not in op:
        raise PatchValidationError(f"operation {op.get('op')!r} requires member {member!r}")
    return op[member]


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise PatchValidationError("each patch operation must be an object")
    name = op.get("op")
    if name not in _OPERATIONS:
        raise PatchValidationError(f"unknown or missing 'op': {name!r}")
    path = parse_pointer(_require(op, "path"))

    if name == "add":
        return _add(doc, path, copy.deepcopy(_require(op, "value")))
    if name == "remove":
        return _remove(doc, path)
    if name == "replace":
        return _replace(doc, path, copy.deepcopy(_require(op, "value")))
    if name == "test":
        expected = _require(op, "value")
        actual = _get(doc, path)
        if not _json_equal(actual, expected):
            raise PatchTestFailed(f"test failed at {op['path']!r}")
        return doc
    # move / copy
    src = parse_pointer(_require(op, "from"))
    if name == "copy":
        value = copy.deepcopy(_get(doc, src))
        return _add(doc, path, value)
    # move
    if len(path) > len(src) and path[: len(src)] == src:
        raise PatchOperationError("move 'from' must not be a proper prefix of 'path'")
    value = _get(doc, src)
    doc = _remove(doc, src)
    return _add(doc, path, value)


def apply_patch(document: Any, patch: list) -> Any:
    """Apply an RFC 6902 patch and return the resulting document.

    The inputs are not modified. If any operation fails, a ``JsonPatchError``
    is raised and no partial result escapes (the working copy is discarded).
    """
    if not isinstance(patch, list):
        raise PatchValidationError("patch must be a list of operations")
    work = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            work = _apply_one(work, op)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return work
