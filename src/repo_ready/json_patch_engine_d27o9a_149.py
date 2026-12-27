"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` never mutates the caller's document. The patch is applied to a
deep copy, operation by operation, and the copy is only returned when every
operation succeeds. Any failure raises :class:`JsonPatchError` and the caller
receives nothing, which gives atomic rollback.

Pointers are validated strictly: only ``~0`` and ``~1`` escapes are accepted,
array indices must be canonical non-negative integers within bounds, and
``-`` is only meaningful as the append position for ``add``. Only the standard
library is used.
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
    "json_equal",
    "parse_pointer",
    "unescape_token",
]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_TILDE_RE = re.compile(r"~(?![01])")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPointerError(ValueError):
    """Raised for a malformed JSON Pointer (RFC 6901) or unresolvable target."""


class JsonPatchError(ValueError):
    """Raised when a JSON Patch document is malformed or an operation fails."""


def escape_token(token: str) -> str:
    """Escape a reference token: ``~`` becomes ``~0`` and ``/`` becomes ``~1``."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token, applying ``~1`` before ``~0`` per RFC 6901."""
    if _BAD_TILDE_RE.search(token) or token.endswith("~"):
        raise JsonPointerError(f"invalid '~' escape in token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of a JSON Pointer.

    The empty string denotes the whole document and yields ``[]``. Any other
    pointer must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _parse_index(token: str) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    return int(token)


def _step(container: Any, token: str, path: str) -> Any:
    """Return the child of ``container`` addressed by ``token``; it must exist."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"key {token!r} not found at {path!r}")
        return container[token]
    if isinstance(container, list):
        index = _parse_index(token)
        if index >= len(container):
            raise JsonPointerError(f"index {index} out of range at {path!r}")
        return container[index]
    raise JsonPointerError(f"cannot descend into scalar at {path!r}")


def _resolve(document: Any, tokens: list[str], pointer: str) -> Any:
    node = document
    for token in tokens:
        node = _step(node, token, pointer)
    return node


def _parent_and_key(document: Any, tokens: list[str], pointer: str) -> tuple[Any, str]:
    if not tokens:
        raise JsonPointerError("the root document has no parent")
    return _resolve(document, tokens[:-1], pointer), tokens[-1]


def json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality that keeps booleans distinct from numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    return False


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent, key = _parent_and_key(document, tokens, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            index = _parse_index(key)
            if index > len(parent):
                raise JsonPointerError(f"index {index} out of range for add at {pointer!r}")
            parent.insert(index, value)
    else:
        raise JsonPointerError(f"cannot add into scalar at {pointer!r}")
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    parent, key = _parent_and_key(document, tokens, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found for remove at {pointer!r}")
        del parent[key]
    elif isinstance(parent, list):
        index = _parse_index(key)
        if index >= len(parent):
            raise JsonPointerError(f"index {index} out of range for remove at {pointer!r}")
        del parent[index]
    else:
        raise JsonPointerError(f"cannot remove from scalar at {pointer!r}")
    return document


def _replace(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent, key = _parent_and_key(document, tokens, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found for replace at {pointer!r}")
        parent[key] = value
    elif isinstance(parent, list):
        index = _parse_index(key)
        if index >= len(parent):
            raise JsonPointerError(f"index {index} out of range for replace at {pointer!r}")
        parent[index] = value
    else:
        raise JsonPointerError(f"cannot replace in scalar at {pointer!r}")
    return document


def _require(op: dict[str, Any], member: str) -> Any:
    if member not in op:
        raise JsonPatchError(f"operation {op.get('op')!r} is missing required member {member!r}")
    return op[member]


def _apply_one(document: Any, op: dict[str, Any]) -> Any:
    name = op.get("op")
    if name not in _OPERATIONS:
        raise JsonPatchError(f"unknown or missing operation {name!r}")
    path = _require(op, "path")
    if not isinstance(path, str):
        raise JsonPatchError("'path' must be a string")
    tokens = parse_pointer(path)

    if name == "add":
        return _add(document, tokens, copy.deepcopy(_require(op, "value")), path)
    if name == "replace":
        return _replace(document, tokens, copy.deepcopy(_require(op, "value")), path)
    if name == "remove":
        if not tokens:
            raise JsonPatchError("'remove' cannot target the root document")
        return _remove(document, tokens, path)
    if name == "test":
        expected = _require(op, "value")
        actual = _resolve(document, tokens, path)
        if not json_equal(actual, expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    # move and copy
    source = _require(op, "from")
    if not isinstance(source, str):
        raise JsonPatchError("'from' must be a string")
    from_tokens = parse_pointer(source)
    if name == "move":
        if len(tokens) > len(from_tokens) and tokens[: len(from_tokens)] == from_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        if tokens == from_tokens:
            _resolve(document, from_tokens, source)
            return document
        value = _resolve(document, from_tokens, source)
        document = _remove(document, from_tokens, source)
        return _add(document, tokens, value, path)
    value = copy.deepcopy(_resolve(document, from_tokens, source))
    return _add(document, tokens, value, path)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input ``document`` and ``patch`` are left untouched. If any operation
    fails, :class:`JsonPatchError` is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        if not isinstance(op, dict):
            raise JsonPatchError(f"operation {index} must be an object")
        try:
            working = _apply_one(working, op)
        except (JsonPointerError, JsonPatchError) as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return working
