"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

``apply_patch(document, patch)`` returns a new document with the operations
applied in order.  The caller's ``document`` is never mutated: all work happens
on a deep copy, so any failure (raised as ``JsonPatchError``) leaves the input
untouched and no partial result is returned (atomic rollback).

Supported operations: ``add``, ``remove``, ``replace``, ``move``, ``copy`` and
``test``.  Pointers are validated strictly: each reference token must be
escaped correctly (``~0`` and ``~1`` only), array indices must be canonical
non-negative integers within range, and parents must exist.
"""

from __future__ import annotations

import copy
from typing import Any, Iterable, List, Mapping, Sequence

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "PatchOperationError",
    "parse_pointer",
    "unescape_token",
    "escape_token",
    "resolve_pointer",
    "apply_patch",
]

_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(Exception):
    """Base class for all JSON Pointer and JSON Patch failures."""


class JsonPointerError(JsonPatchError):
    """A JSON Pointer string or traversal is invalid."""


class PatchOperationError(JsonPatchError):
    """A patch operation is malformed or cannot be applied."""


def escape_token(token: str) -> str:
    """Escape a reference token per RFC 6901 (``~`` -> ``~0``, ``/`` -> ``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token per RFC 6901.

    ``~1`` is decoded before ``~0`` so that ``~01`` decodes to ``~1``.
    Any ``~`` not followed by ``0`` or ``1`` is an error.
    """
    out: List[str] = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in "01":
                raise JsonPointerError(f"invalid escape in reference token {token!r}")
            out.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> List[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    The empty string denotes the whole document and yields ``[]``.
    Any other pointer must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"JSON Pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _is_index(token: str) -> bool:
    """True for canonical array indices: ``0`` or digits without leading zeros."""
    if not token.isdigit() or not token.isascii():
        return False
    return token == "0" or token[0] != "0"


def _array_index(token: str, container: Sequence[Any], allow_end: bool) -> int:
    if token == "-" and allow_end:
        return len(container)
    if not _is_index(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"key {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into scalar value at {token!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value addressed by ``pointer`` within ``document``."""
    node = document
    for token in parse_pointer(pointer):
        node = _child(node, token)
    return node


def _parent_and_key(document: Any, pointer: str) -> tuple:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPointerError("operation requires a non-root path")
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token)
    return parent, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    if not parse_pointer(pointer):
        return value
    parent, key = _parent_and_key(document, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(key, parent, allow_end=True), value)
    else:
        raise JsonPointerError("parent of add target is a scalar")
    return document


def _remove(document: Any, pointer: str) -> Any:
    parent, key = _parent_and_key(document, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_array_index(key, parent, allow_end=False)]
    else:
        raise JsonPointerError("parent of remove target is a scalar")
    return document


def _replace(document: Any, pointer: str, value: Any) -> Any:
    if not parse_pointer(pointer):
        return value
    parent, key = _parent_and_key(document, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_array_index(key, parent, allow_end=False)] = value
    else:
        raise JsonPointerError("parent of replace target is a scalar")
    return document


def _json_equal(a: Any, b: Any) -> bool:
    """Equality where booleans never equal numbers (JSON semantics)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (Mapping, list)) or isinstance(b, (Mapping, list)):
        return False
    return a == b


def _is_proper_prefix(prefix: str, path: str) -> bool:
    """True when ``path`` lies strictly inside the subtree at ``prefix``."""
    return path.startswith(prefix + "/") if prefix else path != ""


def _require_str(op: Mapping[str, Any], field: str, index: int) -> str:
    if field not in op:
        raise PatchOperationError(f"operation {index} missing '{field}'")
    if not isinstance(op[field], str):
        raise PatchOperationError(f"operation {index} '{field}' must be a string")
    return op[field]


def _apply_one(document: Any, op: Any, index: int) -> Any:
    if not isinstance(op, Mapping):
        raise PatchOperationError(f"operation {index} must be an object")
    name = op.get("op")
    if name not in _OPS:
        raise PatchOperationError(f"operation {index} has unknown op {name!r}")
    path = _require_str(op, "path", index)
    try:
        if name == "add":
            if "value" not in op:
                raise PatchOperationError(f"operation {index} missing 'value'")
            return _add(document, path, copy.deepcopy(op["value"]))
        if name == "replace":
            if "value" not in op:
                raise PatchOperationError(f"operation {index} missing 'value'")
            return _replace(document, path, copy.deepcopy(op["value"]))
        if name == "remove":
            if not parse_pointer(path):
                raise PatchOperationError("cannot remove the document root")
            return _remove(document, path)
        if name == "test":
            if "value" not in op:
                raise PatchOperationError(f"operation {index} missing 'value'")
            actual = resolve_pointer(document, path)
            if not _json_equal(actual, op["value"]):
                raise PatchOperationError(f"test failed at {path!r}")
            return document
        # move / copy
        src = _require_str(op, "from", index)
        parse_pointer(src)  # validate source pointer syntax
        if name == "move":
            if _is_proper_prefix(src, path):
                raise PatchOperationError("cannot move a location into its own descendant")
            if src == path:
                resolve_pointer(document, src)
                return document
            value = resolve_pointer(document, src)
            document = _remove(document, src)
            return _add(document, path, value)
        # copy
        value = copy.deepcopy(resolve_pointer(document, src))
        return _add(document, path, value)
    except JsonPatchError as exc:
        if isinstance(exc, PatchOperationError):
            raise
        raise PatchOperationError(f"operation {index} ({name}) failed: {exc}") from exc


def apply_patch(document: Any, patch: Iterable[Any]) -> Any:
    """Apply an RFC 6902 patch and return the resulting document.

    The input ``document`` is not modified.  If any operation fails, a
    ``JsonPatchError`` is raised and no result is produced; the caller's
    original document remains unchanged.
    """
    if isinstance(patch, (str, bytes, Mapping)) or not isinstance(patch, Iterable):
        raise PatchOperationError("patch must be a list of operations")
    ops = list(patch)
    working = copy.deepcopy(document)
    for index, op in enumerate(ops):
        working = _apply_one(working, op, index)
    return working
