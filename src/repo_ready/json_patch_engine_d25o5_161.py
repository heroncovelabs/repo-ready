"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

The public entry point is :func:`apply_patch`, which never mutates its inputs.
The patch is applied to a deep copy of the document; if any operation fails the
copy is discarded and the caller sees a :class:`JsonPatchError`, so the result
is atomic (all or nothing).
"""

from __future__ import annotations

import copy
import re
from typing import Any, Iterable

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "parse_pointer",
    "unescape_token",
    "escape_token",
    "resolve_pointer",
    "apply_patch",
    "OPERATIONS",
]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

_ARRAY_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")


class JsonPointerError(ValueError):
    """Raised for malformed or unresolvable JSON Pointers."""


class JsonPatchError(ValueError):
    """Raised for malformed patches or failed patch operations."""


# ---------------------------------------------------------------------------
# RFC 6901 JSON Pointer
# ---------------------------------------------------------------------------

def unescape_token(token: str) -> str:
    """Unescape a single reference token: ``~1`` -> ``/`` then ``~0`` -> ``~``."""
    out = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in ("0", "1"):
                raise JsonPointerError(f"invalid escape in token {token!r}")
            out.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def escape_token(token: str) -> str:
    """Escape a raw key for use inside a JSON Pointer (``~`` -> ``~0``, ``/`` -> ``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` refers to the whole document and yields ``[]``. Any non-empty pointer
    must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(part) for part in pointer[1:].split("/")]


def _child(container: Any, token: str) -> Any:
    """Return the child of ``container`` addressed by ``token`` (must exist)."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"key not found: {token!r}")
        return container[token]
    if isinstance(container, list):
        index = _parse_index(token, allow_dash=False)
        if index >= len(container):
            raise JsonPointerError(f"array index out of range: {token!r}")
        return container[index]
    raise JsonPointerError(f"cannot traverse into scalar at {token!r}")


def _parse_index(token: str, *, allow_dash: bool) -> int:
    """Validate an array index token. ``-`` is only allowed when ``allow_dash``."""
    if allow_dash and token == "-":
        return -1
    if not _ARRAY_INDEX_RE.match(token):
        raise JsonPointerError(f"invalid array index: {token!r}")
    return int(token)


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` within ``doc`` (``doc`` is not modified)."""
    node = doc
    for token in parse_pointer(pointer):
        node = _child(node, token)
    return node


# ---------------------------------------------------------------------------
# RFC 6902 JSON Patch
# ---------------------------------------------------------------------------

def _json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality that does not treat ``True`` as ``1``."""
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


def _parent_and_key(doc: Any, tokens: list[str]) -> tuple[Any, str]:
    """Walk to the parent container of the last token. Requires non-empty tokens."""
    parent = doc
    for token in tokens[:-1]:
        parent = _child(parent, token)
    last = tokens[-1]
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {last!r} is not a container")
    return parent, last


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _parent_and_key(doc, tokens)
    if isinstance(parent, dict):
        parent[key] = value
    else:
        index = _parse_index(key, allow_dash=True)
        if index == -1:
            parent.append(value)
        else:
            if index > len(parent):
                raise JsonPointerError(f"array index out of range: {key!r}")
            parent.insert(index, value)
    return doc


def _remove(doc: Any, tokens: list[str]) -> tuple[Any, Any]:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent, key = _parent_and_key(doc, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key not found: {key!r}")
        return doc, parent.pop(key)
    index = _parse_index(key, allow_dash=False)
    if index >= len(parent):
        raise JsonPointerError(f"array index out of range: {key!r}")
    return doc, parent.pop(index)


def _replace(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _parent_and_key(doc, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key not found: {key!r}")
        parent[key] = value
    else:
        index = _parse_index(key, allow_dash=False)
        if index >= len(parent):
            raise JsonPointerError(f"array index out of range: {key!r}")
        parent[index] = value
    return doc


def _check_patch_shape(op: Any, index: int) -> None:
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation {index} is not an object")
    name = op.get("op")
    if name not in OPERATIONS:
        raise JsonPatchError(f"operation {index} has unknown op {name!r}")
    if not isinstance(op.get("path"), str):
        raise JsonPatchError(f"operation {index} requires a string 'path'")
    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError(f"operation {index} ({name}) requires 'value'")
    if name in ("move", "copy") and not isinstance(op.get("from"), str):
        raise JsonPatchError(f"operation {index} ({name}) requires a string 'from'")


def _apply_one(doc: Any, op: dict[str, Any]) -> Any:
    name = op["op"]
    path_tokens = parse_pointer(op["path"])

    if name == "add":
        return _add(doc, path_tokens, copy.deepcopy(op["value"]))
    if name == "replace":
        return _replace(doc, path_tokens, copy.deepcopy(op["value"]))
    if name == "remove":
        doc, _ = _remove(doc, path_tokens)
        return doc
    if name == "test":
        actual = resolve_pointer(doc, op["path"])
        if not _json_equal(actual, op["value"]):
            raise JsonPatchError(f"test failed at {op['path']!r}")
        return doc

    # move / copy
    from_tokens = parse_pointer(op["from"])
    if name == "move":
        if from_tokens and path_tokens[: len(from_tokens)] == from_tokens and len(path_tokens) > len(from_tokens):
            raise JsonPatchError(
                f"cannot move {op['from']!r} into its own descendant {op['path']!r}"
            )
        value = resolve_pointer(doc, op["from"])
        doc, _ = _remove(doc, from_tokens)
        return _add(doc, path_tokens, value)
    # copy
    value = copy.deepcopy(resolve_pointer(doc, op["from"]))
    return _add(doc, path_tokens, value)


def apply_patch(document: Any, patch: Iterable[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch to ``document`` and return the new document.

    Neither ``document`` nor ``patch`` is mutated. The operations run on a deep
    copy; if any operation (or any shape check) fails, a :class:`JsonPatchError`
    is raised and no partial result is returned, so the caller's document is
    unchanged (atomic rollback).
    """
    ops = list(patch)
    for i, op in enumerate(ops):
        _check_patch_shape(op, i)

    working = copy.deepcopy(document)
    for i, op in enumerate(ops):
        try:
            working = _apply_one(working, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {i} ({op['op']}) failed: {exc}") from exc
        except JsonPointerError as exc:
            raise JsonPatchError(f"operation {i} ({op['op']}) failed: {exc}") from exc
    return working
