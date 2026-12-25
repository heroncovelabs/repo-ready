"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

The public entry point is :func:`apply_patch`. It never mutates the caller's
document or patch: all operations run against a deep copy, so any failure
leaves the original untouched (atomic rollback).
"""

from __future__ import annotations

import copy
from typing import Any, List, Sequence

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "PatchTestFailed",
    "parse_pointer",
    "unescape_token",
    "escape_token",
    "resolve_pointer",
    "json_equal",
    "apply_patch",
]

_VALID_OPS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class JsonPatchError(Exception):
    """Raised when a patch cannot be applied. The document is left unchanged."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed JSON Pointers (RFC 6901) or unresolvable pointers."""


class PatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match."""


def escape_token(token: str) -> str:
    """Escape a reference token: ``~`` -> ``~0`` then ``/`` -> ``~1``."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token. Only ``~0`` and ``~1`` are valid escapes.

    Per RFC 6901 section 4, ``~1`` is decoded before ``~0``.
    """
    result: List[str] = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in ("0", "1"):
                raise JsonPointerError(f"invalid escape '~' in token {token!r}")
            result.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            result.append(ch)
            i += 1
    return "".join(result)


def parse_pointer(pointer: Any) -> List[str]:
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
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _parse_index(token: str, container: list, allow_end: bool) -> int:
    """Validate an array index token. ``-`` is only valid where allow_end is set."""
    if token == "-":
        if allow_end:
            return len(container)
        raise JsonPointerError("'-' index refers past the end of the array")
    if not token.isdigit() or not token.isascii():
        raise JsonPointerError(f"invalid array index {token!r}")
    if len(token) > 1 and token[0] == "0":
        raise JsonPointerError(f"array index has leading zero: {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range")
    return index


def _step(container: Any, token: str, allow_end: bool = False) -> Any:
    """Return the child of ``container`` selected by ``token`` (read access)."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"key {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_parse_index(token, container, allow_end)]
    raise JsonPointerError(f"cannot descend into scalar with token {token!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` within ``document`` (no copy is made)."""
    node = document
    for token in parse_pointer(pointer):
        node = _step(node, token)
    return node


def json_equal(a: Any, b: Any) -> bool:
    """JSON equality: booleans are never equal to numbers (unlike Python ==)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(
            json_equal(a[k], b[k]) for k in a
        )
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(
            json_equal(x, y) for x, y in zip(a, b)
        )
    return type(a) is type(b) and a == b


def _split_parent(document: Any, pointer: str) -> tuple:
    """Return (parent_container, final_token) for a non-root pointer.

    Raises if the pointer is the root or its parent does not exist.
    """
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPointerError("operation requires a non-root path")
    node = document
    for token in tokens[:-1]:
        node = _step(node, token)
    return node, tokens[-1]


def _add(document: Any, path: str, value: Any) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        return value
    parent, key = _split_parent(document, path)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_parse_index(key, parent, allow_end=True), value)
    else:
        raise JsonPointerError("parent of add target is a scalar")
    return document


def _remove(document: Any, path: str) -> tuple:
    parent, key = _split_parent(document, path)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found")
        removed = parent.pop(key)
    elif isinstance(parent, list):
        removed = parent.pop(_parse_index(key, parent, allow_end=False))
    else:
        raise JsonPointerError("parent of remove target is a scalar")
    return document, removed


def _replace(document: Any, path: str, value: Any) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        return value
    parent, key = _split_parent(document, path)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_parse_index(key, parent, allow_end=False)] = value
    else:
        raise JsonPointerError("parent of replace target is a scalar")
    return document


def _check_not_descendant(from_path: str, path: str) -> None:
    """Reject moving/copying a location into its own subtree."""
    if from_path == path:
        return
    if path.startswith(from_path + "/"):
        raise JsonPatchError(
            f"cannot move or copy {from_path!r} into its own descendant {path!r}"
        )


def _require_member(op: dict, name: str) -> Any:
    if name not in op:
        raise JsonPatchError(f"operation {op.get('op')!r} missing '{name}'")
    return op[name]


def _apply_one(document: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("each patch operation must be an object")
    name = op.get("op")
    if name not in _VALID_OPS:
        raise JsonPatchError(f"unknown or missing op: {name!r}")
    path = _require_member(op, "path")
    if not isinstance(path, str):
        raise JsonPointerError("'path' must be a string")

    if name == "add":
        return _add(document, path, copy.deepcopy(_require_member(op, "value")))
    if name == "replace":
        return _replace(document, path, copy.deepcopy(_require_member(op, "value")))
    if name == "remove":
        document, _ = _remove(document, path)
        return document
    if name == "test":
        expected = _require_member(op, "value")
        actual = resolve_pointer(document, path)
        if not json_equal(actual, expected):
            raise PatchTestFailed(f"test failed at {path!r}")
        return document

    from_path = _require_member(op, "from")
    if not isinstance(from_path, str):
        raise JsonPointerError("'from' must be a string")
    parse_pointer(from_path)  # validates syntax
    if name == "copy":
        value = copy.deepcopy(resolve_pointer(document, from_path))
        return _add(document, path, value)

    # move
    _check_not_descendant(from_path, path)
    if from_path == path:
        resolve_pointer(document, from_path)  # must exist
        return document
    document, value = _remove(document, from_path)
    return _add(document, path, value)


def apply_patch(document: Any, patch: Sequence[Any]) -> Any:
    """Apply an RFC 6902 patch and return the resulting document.

    The input ``document`` and ``patch`` are never modified. If any operation
    fails, a :class:`JsonPatchError` (or subclass) is raised and no partial
    result is returned, so the caller's data is never half-patched.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            working = _apply_one(working, op)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return working
