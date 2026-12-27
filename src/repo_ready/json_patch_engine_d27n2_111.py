"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

The patch is applied to a deep copy of the document. If any operation fails,
the copy is discarded and the caller's input is left untouched (atomic rollback).
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "PointerError", "apply_patch", "parse_pointer", "json_equal"]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

# RFC 6901: array indices are "0" or a non-zero-leading decimal number.
# fullmatch is required: re.match with "$" would accept a trailing newline.
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"(?:[^~]|~[01])*")


class JsonPatchError(Exception):
    """Raised when a patch or pointer is invalid or cannot be applied."""


class PointerError(JsonPatchError):
    """Raised when a JSON Pointer string is malformed or does not resolve."""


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
        if not _ESCAPE_RE.fullmatch(raw):
            raise PointerError(f"invalid escape sequence in pointer token {raw!r}")
        # Order matters: ~1 must be decoded before ~0.
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, allow_end: bool = False) -> int | None:
    """Return the integer index for an array token, or None for '-' when allowed."""
    if token == "-":
        if allow_end:
            return None
        raise PointerError("'-' cannot be used to address an existing array element")
    if not _INDEX_RE.fullmatch(token):
        raise PointerError(f"invalid array index {token!r}")
    return int(token)


def _child(container: Any, token: str) -> Any:
    """Return the existing child addressed by token, raising if missing."""
    if isinstance(container, dict):
        if token not in container:
            raise PointerError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        index = _array_index(token)
        if index >= len(container):
            raise PointerError(f"array index {index} out of range")
        return container[index]
    raise PointerError(f"cannot traverse into scalar value with token {token!r}")


def _resolve(doc: Any, tokens: list[str]) -> Any:
    node = doc
    for token in tokens:
        node = _child(node, token)
    return node


def _parent_and_key(doc: Any, tokens: list[str]) -> tuple[Any, str]:
    if not tokens:
        raise PointerError("root pointer has no parent")
    return _resolve(doc, tokens[:-1]), tokens[-1]


def json_equal(a: Any, b: Any) -> bool:
    """JSON equality: booleans are never equal to numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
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
    if isinstance(b, (dict, list)):
        return False
    return a == b


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _parent_and_key(doc, tokens)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        index = _array_index(key, allow_end=True)
        if index is None:
            parent.append(value)
        elif index > len(parent):
            raise PointerError(f"array index {index} out of range for add")
        else:
            parent.insert(index, value)
    else:
        raise PointerError("cannot add into a scalar value")
    return doc


def _remove(doc: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise PointerError("cannot remove the document root")
    parent, key = _parent_and_key(doc, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise PointerError(f"member {key!r} not found for remove")
        del parent[key]
    elif isinstance(parent, list):
        index = _array_index(key)
        if index >= len(parent):
            raise PointerError(f"array index {index} out of range for remove")
        del parent[index]
    else:
        raise PointerError("cannot remove from a scalar value")
    return doc


def _replace(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    _child(_resolve(doc, tokens[:-1]), tokens[-1])  # target must exist
    parent, key = _parent_and_key(doc, tokens)
    if isinstance(parent, dict):
        parent[key] = value
    else:
        parent[_array_index(key)] = value
    return doc


def _is_proper_prefix(prefix: list[str], tokens: list[str]) -> bool:
    return len(prefix) < len(tokens) and tokens[: len(prefix)] == prefix


def _apply_one(doc: Any, op: dict) -> Any:
    kind = op.get("op")
    if kind not in OPERATIONS:
        raise JsonPatchError(f"unsupported operation {kind!r}")
    if not isinstance(op.get("path"), str):
        raise JsonPatchError(f"{kind} requires a string 'path'")
    path = parse_pointer(op["path"])

    if kind in ("add", "replace", "test"):
        if "value" not in op:
            raise JsonPatchError(f"{kind} requires a 'value' member")

    if kind == "add":
        return _add(doc, path, copy.deepcopy(op["value"]))
    if kind == "remove":
        return _remove(doc, path)
    if kind == "replace":
        return _replace(doc, path, copy.deepcopy(op["value"]))
    if kind == "test":
        actual = _resolve(doc, path)
        if not json_equal(actual, op["value"]):
            raise JsonPatchError(f"test failed at {op['path']!r}")
        return doc

    # move and copy need a 'from' pointer.
    if not isinstance(op.get("from"), str):
        raise JsonPatchError(f"{kind} requires a string 'from'")
    source = parse_pointer(op["from"])
    if kind == "move" and _is_proper_prefix(source, path):
        raise JsonPatchError("cannot move a location into its own descendant")
    value = copy.deepcopy(_resolve(doc, source))
    if kind == "copy":
        return _add(doc, path, value)
    doc = _remove(doc, source)
    return _add(doc, path, value)


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input document and patch are never mutated. If any operation fails,
    a JsonPatchError is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        if not isinstance(op, dict):
            raise JsonPatchError(f"operation {index} must be an object")
        try:
            working = _apply_one(working, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
        except (IndexError, KeyError, TypeError) as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return working
