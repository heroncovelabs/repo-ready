"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

Public API:

* ``parse_pointer(pointer)`` -> list of unescaped reference tokens.
* ``resolve_pointer(document, pointer)`` -> value at the pointer (no mutation).
* ``apply_patch(document, patch)`` -> new document with the patch applied.

``apply_patch`` never mutates its inputs. It works on a deep copy and only
returns the result when every operation succeeded; any failure raises
``PatchError`` and leaves the caller's document untouched (atomic rollback).
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "PatchError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
    "escape_token",
    "unescape_token",
]

_ARRAY_INDEX = re.compile(r"^(0|[1-9][0-9]*)$")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class PatchError(Exception):
    """Raised for invalid pointers, invalid patch documents, or failed operations."""


# ---------------------------------------------------------------------------
# JSON Pointer (RFC 6901)
# ---------------------------------------------------------------------------

def escape_token(token: str) -> str:
    """Escape a reference token: ``~`` -> ``~0`` and ``/`` -> ``~1``."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token. ``~1`` becomes ``/`` first, then ``~0`` becomes ``~``.

    Any ``~`` not followed by ``0`` or ``1`` is invalid.
    """
    if re.search(r"~(?![01])", token):
        raise PatchError(f"invalid escape sequence in pointer token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` refers to the whole document and yields ``[]``. A non-empty pointer
    must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise PatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PatchError(f"pointer {pointer!r} must be empty or start with '/'")
    return [unescape_token(part) for part in pointer[1:].split("/")]


def _parse_index(token: str, container: list[Any], allow_end: bool = False) -> int:
    """Validate an array index token against a list.

    Indices must be canonical non-negative integers (no sign, no leading zeros).
    The bound is ``len - 1`` normally, or ``len`` when ``allow_end`` is set.
    """
    if not _ARRAY_INDEX.match(token):
        raise PatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise PatchError(f"array index {index} out of range for list of length {len(container)}")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise PatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_parse_index(token, container)]
    raise PatchError(f"cannot traverse into scalar value with token {token!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` refers to. Does not mutate ``document``."""
    current = document
    for token in parse_pointer(pointer):
        current = _child(current, token)
    return current


def _parent_and_key(document: Any, tokens: list[str]) -> tuple[Any, str]:
    if not tokens:
        raise PatchError("operation requires a non-root pointer")
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token)
    return parent, tokens[-1]


# ---------------------------------------------------------------------------
# Primitive mutations (operate on a working copy only)
# ---------------------------------------------------------------------------

def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _parent_and_key(document, tokens)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_parse_index(key, parent, allow_end=True), value)
    else:
        raise PatchError(f"cannot add member {key!r} to scalar value")
    return document


def _remove(document: Any, tokens: list[str]) -> tuple[Any, Any]:
    """Remove the target; return (new_document, removed_value)."""
    if not tokens:
        raise PatchError("cannot remove the document root")
    parent, key = _parent_and_key(document, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise PatchError(f"member {key!r} does not exist")
        removed = parent.pop(key)
    elif isinstance(parent, list):
        if key == "-":
            raise PatchError("'-' cannot be used as a target for remove")
        removed = parent.pop(_parse_index(key, parent))
    else:
        raise PatchError(f"cannot remove member {key!r} from scalar value")
    return document, removed


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _parent_and_key(document, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise PatchError(f"member {key!r} does not exist")
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            raise PatchError("'-' cannot be used as a target for replace")
        parent[_parse_index(key, parent)] = value
    else:
        raise PatchError(f"cannot replace member {key!r} in scalar value")
    return document


def _json_equal(a: Any, b: Any) -> bool:
    """JSON equality: booleans never equal numbers; containers compare structurally."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return a == b


# ---------------------------------------------------------------------------
# Patch application
# ---------------------------------------------------------------------------

def _require(op: dict[str, Any], member: str) -> Any:
    if member not in op:
        raise PatchError(f"operation {op.get('op')!r} requires member {member!r}")
    return op[member]


def _apply_one(document: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise PatchError("each patch operation must be an object")
    name = op.get("op")
    if name not in _OPERATIONS:
        raise PatchError(f"unknown operation {name!r}")
    path = _require(op, "path")
    if not isinstance(path, str):
        raise PatchError("'path' must be a string")
    tokens = parse_pointer(path)

    if name == "add":
        return _add(document, tokens, copy.deepcopy(_require(op, "value")))

    if name == "replace":
        return _replace(document, tokens, copy.deepcopy(_require(op, "value")))

    if name == "remove":
        document, _ = _remove(document, tokens)
        return document

    if name == "test":
        expected = _require(op, "value")
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, expected):
            raise PatchError(f"test failed at {path!r}")
        return document

    # copy and move need a source pointer.
    source = _require(op, "from")
    if not isinstance(source, str):
        raise PatchError("'from' must be a string")
    source_tokens = parse_pointer(source)

    if name == "copy":
        value = copy.deepcopy(resolve_pointer(document, source))
        return _add(document, tokens, value)

    # name == "move"
    if len(tokens) > len(source_tokens) and tokens[: len(source_tokens)] == source_tokens:
        raise PatchError(f"cannot move {source!r} into its own descendant {path!r}")
    document, value = _remove(document, source_tokens)
    return _add(document, tokens, value)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the resulting document.

    The input ``document`` and ``patch`` are not modified. If any operation
    fails, ``PatchError`` is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise PatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            working = _apply_one(working, op)
        except PatchError as exc:
            raise PatchError(f"operation {index} failed: {exc}") from None
    return working
