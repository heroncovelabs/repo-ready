"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

Patches are applied to a deep copy of the input document. If any operation
fails, the exception propagates and the caller's document is never modified,
so the apply is atomic.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "PatchOperationError",
    "PatchTestFailed",
    "apply_patch",
    "escape_token",
    "unescape_token",
    "parse_pointer",
    "resolve_pointer",
    "json_equal",
]

_ARRAY_INDEX = re.compile(r"^(0|[1-9][0-9]*)$")
_VALID_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(Exception):
    """Base class for all JSON Patch / Pointer errors."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed or unresolvable JSON Pointers."""


class PatchOperationError(JsonPatchError):
    """Raised for malformed patch documents or failing operations."""


class PatchTestFailed(PatchOperationError):
    """Raised when a ``test`` operation does not match."""


# --------------------------------------------------------------------------
# RFC 6901 pointers
# --------------------------------------------------------------------------

def escape_token(token: str) -> str:
    """Escape a reference token: ``~`` -> ``~0`` then ``/`` -> ``~1``."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token; ``~1`` -> ``/`` first, then ``~0`` -> ``~``.

    Any ``~`` not followed by ``0`` or ``1`` is invalid.
    """
    i = 0
    out: list[str] = []
    while i < len(token):
        ch = token[i]
        if ch == "~":
            nxt = token[i + 1] if i + 1 < len(token) else ""
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise JsonPointerError(f"invalid escape '~{nxt}' in token {token!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(t) for t in pointer[1:].split("/")]


def _index(token: str, container: list[Any], pointer: str, allow_end: bool) -> int:
    if allow_end and token == "-":
        return len(container)
    if not _ARRAY_INDEX.match(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    idx = int(token)
    limit = len(container) + (1 if allow_end else 0)
    if idx >= limit:
        raise JsonPointerError(f"array index {idx} out of range in {pointer!r}")
    return idx


def _step(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"missing key {token!r} in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, container, pointer, allow_end=False)]
    raise JsonPointerError(f"cannot traverse scalar at {token!r} in {pointer!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value referenced by ``pointer`` (does not copy)."""
    node = document
    for token in parse_pointer(pointer):
        node = _step(node, token, pointer)
    return node


def json_equal(a: Any, b: Any) -> bool:
    """JSON equality: booleans are not equal to numbers (``True != 1``)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if type(a) is not type(b) and not (a is None and b is None):
        return False
    return a == b


# --------------------------------------------------------------------------
# RFC 6902 operations
# --------------------------------------------------------------------------

def _split_parent(pointer: str) -> tuple[list[str], str]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise PatchOperationError("operation cannot target the document root")
    return tokens[:-1], tokens[-1]


def _container_at(doc: Any, parent_tokens: list[str], pointer: str) -> Any:
    node = doc
    for token in parent_tokens:
        node = _step(node, token, pointer)
    return node


def _add(doc: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return copy.deepcopy(value)
    parent_tokens, key = _split_parent(pointer)
    parent = _container_at(doc, parent_tokens, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_index(key, parent, pointer, allow_end=True), value)
    else:
        raise PatchOperationError(f"parent of {pointer!r} is not a container")
    return doc


def _remove(doc: Any, pointer: str) -> Any:
    parent_tokens, key = _split_parent(pointer)
    parent = _container_at(doc, parent_tokens, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise PatchOperationError(f"remove: missing key {key!r} in {pointer!r}")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_index(key, parent, pointer, allow_end=False)]
    else:
        raise PatchOperationError(f"parent of {pointer!r} is not a container")
    return doc


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return copy.deepcopy(value)
    parent_tokens, key = _split_parent(pointer)
    parent = _container_at(doc, parent_tokens, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise PatchOperationError(f"replace: missing key {key!r} in {pointer!r}")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_index(key, parent, pointer, allow_end=False)] = value
    else:
        raise PatchOperationError(f"parent of {pointer!r} is not a container")
    return doc


def _is_proper_prefix(prefix: str, pointer: str) -> bool:
    return pointer.startswith(prefix + "/")


def _check_patch_shape(op: Any, index: int) -> None:
    if not isinstance(op, dict):
        raise PatchOperationError(f"operation {index} is not an object")
    name = op.get("op")
    if name not in _VALID_OPS:
        raise PatchOperationError(f"operation {index} has unknown op {name!r}")
    if not isinstance(op.get("path"), str):
        raise PatchOperationError(f"operation {index} requires a string 'path'")
    if name in ("add", "replace", "test") and "value" not in op:
        raise PatchOperationError(f"operation {index} ({name}) requires 'value'")
    if name in ("move", "copy") and not isinstance(op.get("from"), str):
        raise PatchOperationError(f"operation {index} ({name}) requires a string 'from'")


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input ``document`` is never mutated. If any operation fails, a
    ``JsonPatchError`` is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise PatchOperationError("patch must be a list of operations")

    work = copy.deepcopy(document)
    for i, op in enumerate(patch):
        _check_patch_shape(op, i)
        name = op["op"]
        path = op["path"]
        try:
            if name == "add":
                work = _add(work, path, copy.deepcopy(op["value"]))
            elif name == "replace":
                work = _replace(work, path, copy.deepcopy(op["value"]))
            elif name == "remove":
                work = _remove(work, path)
            elif name == "test":
                actual = resolve_pointer(work, path)
                if not json_equal(actual, op["value"]):
                    raise PatchTestFailed(f"operation {i}: test failed at {path!r}")
            elif name in ("move", "copy"):
                src = op["from"]
                if name == "move" and _is_proper_prefix(src, path):
                    raise PatchOperationError(
                        f"operation {i}: cannot move {src!r} into its own descendant {path!r}"
                    )
                value = copy.deepcopy(resolve_pointer(work, src))
                if name == "move":
                    work = _remove(work, src)
                work = _add(work, path, value)
        except PatchTestFailed:
            raise
        except JsonPatchError as exc:
            raise PatchOperationError(f"operation {i} ({name}) failed: {exc}") from exc
    return work
