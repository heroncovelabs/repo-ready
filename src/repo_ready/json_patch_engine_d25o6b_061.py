"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

The public entry point is :func:`apply_patch`. It never mutates the caller's
document or patch: all operations run against a deep copy, and that copy is
only returned when every operation succeeds. Any failure raises a
:class:`JsonPatchError` subclass and the original document is left untouched
(the "rollback").
"""

from __future__ import annotations

import copy
import re
from typing import Any, List, Sequence

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "PatchFormatError",
    "PatchOperationError",
    "PatchTestFailedError",
    "escape_token",
    "unescape_token",
    "parse_pointer",
    "resolve_pointer",
    "json_equal",
    "apply_patch",
]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_ARRAY_INDEX = re.compile(r"^(0|[1-9][0-9]*)$")


class JsonPatchError(Exception):
    """Base class for all JSON Patch / JSON Pointer failures."""


class JsonPointerError(JsonPatchError):
    """A JSON Pointer is syntactically invalid or does not resolve."""


class PatchFormatError(JsonPatchError):
    """The patch document itself is malformed."""


class PatchOperationError(JsonPatchError):
    """A well-formed operation cannot be applied to the document."""


class PatchTestFailedError(JsonPatchError):
    """A ``test`` operation compared unequal values."""


# ---------------------------------------------------------------------------
# RFC 6901 JSON Pointer
# ---------------------------------------------------------------------------

def escape_token(token: str) -> str:
    """Escape a reference token: ``~`` -> ``~0`` then ``/`` -> ``~1``."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token: ``~1`` -> ``/`` then ``~0`` -> ``~``.

    Any ``~`` not followed by ``0`` or ``1`` is an error.
    """
    if re.search(r"~(?![01])", token) or token.endswith("~"):
        raise JsonPointerError(f"invalid escape sequence in token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> List[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` denotes the whole document and yields ``[]``. Any other pointer
    must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(part) for part in pointer[1:].split("/")]


def _child(container: Any, token: str, pointer: str) -> Any:
    """Return ``container[token]`` for an existing member, or raise."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"key {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        index = _existing_index(container, token, pointer)
        return container[index]
    raise JsonPointerError(
        f"cannot traverse into {type(container).__name__} at {pointer!r}"
    )


def _existing_index(items: Sequence[Any], token: str, pointer: str) -> int:
    if not _ARRAY_INDEX.match(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    if index >= len(items):
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value addressed by ``pointer`` (read-only traversal)."""
    current = document
    for token in parse_pointer(pointer):
        current = _child(current, token, pointer)
    return current


# ---------------------------------------------------------------------------
# Equality
# ---------------------------------------------------------------------------

def json_equal(a: Any, b: Any) -> bool:
    """JSON value equality where booleans never equal numbers (1 != true)."""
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


# ---------------------------------------------------------------------------
# Patch application (operates on a private copy)
# ---------------------------------------------------------------------------

def _split_parent(tokens: List[str]) -> tuple[List[str], str]:
    return tokens[:-1], tokens[-1]


def _get_parent(document: Any, parent_tokens: List[str], pointer: str) -> Any:
    current = document
    for token in parent_tokens:
        current = _child(current, token, pointer)
    return current


def _add(document: Any, path: str, value: Any) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        return copy.deepcopy(value)
    parent_tokens, key = _split_parent(tokens)
    parent = _get_parent(document, parent_tokens, path)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            if not _ARRAY_INDEX.match(key):
                raise JsonPointerError(f"invalid array index {key!r} in {path!r}")
            index = int(key)
            if index > len(parent):
                raise PatchOperationError(f"array index {index} out of range in {path!r}")
            parent.insert(index, value)
    else:
        raise JsonPointerError(f"cannot add into {type(parent).__name__} at {path!r}")
    return document


def _remove(document: Any, path: str) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        raise PatchOperationError("cannot remove the document root")
    parent_tokens, key = _split_parent(tokens)
    parent = _get_parent(document, parent_tokens, path)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found in {path!r}")
        del parent[key]
    elif isinstance(parent, list):
        index = _existing_index(parent, key, path)
        del parent[index]
    else:
        raise JsonPointerError(f"cannot remove from {type(parent).__name__} at {path!r}")
    return document


def _replace(document: Any, path: str, value: Any) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        return copy.deepcopy(value)
    parent_tokens, key = _split_parent(tokens)
    parent = _get_parent(document, parent_tokens, path)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found in {path!r}")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_existing_index(parent, key, path)] = value
    else:
        raise JsonPointerError(f"cannot replace in {type(parent).__name__} at {path!r}")
    return document


def _test(document: Any, path: str, value: Any) -> None:
    actual = resolve_pointer(document, path)
    if not json_equal(actual, value):
        raise PatchTestFailedError(f"test failed at {path!r}")


def _is_strict_descendant(path: str, ancestor: str) -> bool:
    """True if ``path`` addresses a strict descendant of ``ancestor``.

    Pointers are compared as raw strings; since ``/`` only appears unescaped
    as a separator, ``ancestor + "/"`` is a reliable prefix test.
    """
    return path.startswith(ancestor + "/")


def _check_operation_shape(index: int, op: Any) -> None:
    where = f"operation {index}"
    if not isinstance(op, dict):
        raise PatchFormatError(f"{where} must be an object")
    name = op.get("op")
    if name not in OPERATIONS:
        raise PatchFormatError(f"{where} has unknown op {name!r}")
    if not isinstance(op.get("path"), str):
        raise PatchFormatError(f"{where} requires a string 'path'")
    if name in ("add", "replace", "test") and "value" not in op:
        raise PatchFormatError(f"{where} ({name}) requires 'value'")
    if name in ("move", "copy"):
        if not isinstance(op.get("from"), str):
            raise PatchFormatError(f"{where} ({name}) requires a string 'from'")


def _apply_one(document: Any, index: int, op: dict) -> Any:
    name = op["op"]
    path = op["path"]
    try:
        if name == "add":
            return _add(document, path, copy.deepcopy(op["value"]))
        if name == "remove":
            return _remove(document, path)
        if name == "replace":
            return _replace(document, path, copy.deepcopy(op["value"]))
        if name == "test":
            _test(document, path, op["value"])
            return document
        source = op["from"]
        if name == "copy":
            value = copy.deepcopy(resolve_pointer(document, source))
            return _add(document, path, value)
        # move
        if _is_strict_descendant(path, source):
            raise PatchOperationError(
                f"cannot move {source!r} into its own descendant {path!r}"
            )
        value = resolve_pointer(document, source)
        if source == path:
            return document
        document = _remove(document, source)
        return _add(document, path, value)
    except JsonPatchError as exc:
        raise type(exc)(f"operation {index} ({name}): {exc}") from None


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply an RFC 6902 ``patch`` (a list of operations) to ``document``.

    Returns a new document. The inputs are never mutated. If any operation
    fails, a :class:`JsonPatchError` is raised and no partial result escapes,
    so the caller's document is unchanged (atomic rollback).
    """
    if not isinstance(patch, list):
        raise PatchFormatError("patch must be a list of operations")
    for index, op in enumerate(patch):
        _check_operation_shape(index, op)

    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        working = _apply_one(working, index, op)
    return working
