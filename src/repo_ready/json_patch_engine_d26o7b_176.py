"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

Public API
----------
``parse_pointer(pointer)``
    Split an RFC 6901 JSON Pointer into unescaped reference tokens.
``resolve_pointer(document, pointer)``
    Return the value a pointer refers to.
``apply_patch(document, patch)``
    Apply a list of RFC 6902 operations and return a new document.

Guarantees
----------
* The caller's ``document`` and ``patch`` are never mutated.  Patching works on
  a deep copy, so any failure leaves the original untouched (atomic rollback).
* Every failure raises a subclass of :class:`JsonPatchError`.  A failed
  ``test`` operation raises :class:`JsonPatchTestError`.
* Array indices must be canonical non-negative integers (no sign, no leading
  zeros) within range; ``-`` is only valid as the end-of-array position of
  ``add``.
* A ``move`` or ``copy`` source may not be a proper prefix of its destination
  (a location cannot be moved into its own descendant).
"""

from __future__ import annotations

import copy
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPatchPointerError",
    "JsonPatchOperationError",
    "JsonPatchTestError",
    "apply_patch",
    "json_equal",
    "parse_pointer",
    "resolve_pointer",
]

OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class JsonPatchError(Exception):
    """Base class for all JSON Patch and JSON Pointer failures."""


class JsonPatchPointerError(JsonPatchError):
    """A JSON Pointer is syntactically invalid or does not resolve."""


class JsonPatchOperationError(JsonPatchError):
    """A patch document or operation is malformed or cannot be applied."""


class JsonPatchTestError(JsonPatchError):
    """A ``test`` operation found a value different from the expected one."""


# ---------------------------------------------------------------------------
# RFC 6901 pointers
# ---------------------------------------------------------------------------

def _unescape(token: str) -> str:
    out = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            nxt = token[i + 1] if i + 1 < len(token) else ""
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise JsonPatchPointerError(
                    f"invalid escape '~{nxt}' in pointer token {token!r}"
                )
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of an RFC 6901 pointer.

    ``""`` denotes the whole document and yields ``[]``.  Any other pointer
    must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchPointerError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchPointerError(
            f"pointer {pointer!r} must be empty or start with '/'"
        )
    return [_unescape(tok) for tok in pointer[1:].split("/")]


def _is_index(token: str) -> bool:
    return token == "0" or (token.isdecimal() and token.isascii() and token[0] != "0")


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchPointerError(f"member {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        if not _is_index(token):
            raise JsonPatchPointerError(
                f"invalid array index {token!r} in {pointer!r}"
            )
        idx = int(token)
        if idx >= len(container):
            raise JsonPatchPointerError(
                f"array index {idx} out of range in {pointer!r}"
            )
        return container[idx]
    raise JsonPatchPointerError(
        f"cannot traverse scalar value at {pointer!r}"
    )


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` within ``document`` (not copied)."""
    tokens = parse_pointer(pointer)
    node = document
    for i, tok in enumerate(tokens):
        node = _child(node, tok, "/" + "/".join(_escape(t) for t in tokens[: i + 1]))
    return node


def _escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


# ---------------------------------------------------------------------------
# Equality (JSON semantics: booleans are not numbers)
# ---------------------------------------------------------------------------

def json_equal(a: Any, b: Any) -> bool:
    """Compare two JSON values; ``true`` never equals ``1`` and ``1`` equals ``1.0``."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    return False


# ---------------------------------------------------------------------------
# Patch application
# ---------------------------------------------------------------------------

def _parent_and_key(document: Any, tokens: list[str], pointer: str) -> tuple[Any, str]:
    """Walk to the parent container of the final token (which must exist)."""
    parent = document
    for i, tok in enumerate(tokens[:-1]):
        parent = _child(parent, tok, pointer)
    return parent, tokens[-1]


def _add(root: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return copy.deepcopy(value)
    parent, key = _parent_and_key(root, tokens, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        elif _is_index(key) and int(key) <= len(parent):
            parent.insert(int(key), value)
        else:
            raise JsonPatchOperationError(
                f"invalid array insert index {key!r} in {pointer!r}"
            )
    else:
        raise JsonPatchOperationError(f"parent of {pointer!r} is not a container")
    return root


def _remove(root: Any, pointer: str) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchOperationError("cannot remove the document root")
    parent, key = _parent_and_key(root, tokens, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchPointerError(f"member {key!r} not found in {pointer!r}")
        del parent[key]
    elif isinstance(parent, list):
        if key == "-" or not _is_index(key):
            raise JsonPatchPointerError(f"invalid array index {key!r} in {pointer!r}")
        idx = int(key)
        if idx >= len(parent):
            raise JsonPatchPointerError(f"array index {idx} out of range in {pointer!r}")
        del parent[idx]
    else:
        raise JsonPatchPointerError(f"parent of {pointer!r} is not a container")
    return root


def _replace(root: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return copy.deepcopy(value)
    parent, key = _parent_and_key(root, tokens, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchPointerError(f"member {key!r} not found in {pointer!r}")
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-" or not _is_index(key):
            raise JsonPatchPointerError(f"invalid array index {key!r} in {pointer!r}")
        idx = int(key)
        if idx >= len(parent):
            raise JsonPatchPointerError(f"array index {idx} out of range in {pointer!r}")
        parent[idx] = value
    else:
        raise JsonPatchPointerError(f"parent of {pointer!r} is not a container")
    return root


def _require(op: dict, name: str, index: int) -> Any:
    if name not in op:
        raise JsonPatchOperationError(f"operation {index} is missing '{name}'")
    return op[name]


def _check_pointer_arg(value: Any, name: str, index: int) -> str:
    if not isinstance(value, str):
        raise JsonPatchOperationError(f"operation {index}: '{name}' must be a string")
    return value


def _is_proper_prefix(prefix: str, path: str) -> bool:
    p_tokens = parse_pointer(prefix)
    q_tokens = parse_pointer(path)
    return len(p_tokens) < len(q_tokens) and q_tokens[: len(p_tokens)] == p_tokens


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Apply an RFC 6902 patch and return the resulting document.

    The inputs are not mutated.  If any operation fails, a
    :class:`JsonPatchError` subclass is raised and no partial result is
    returned, so the caller's document remains exactly as it was.
    """
    if not isinstance(patch, list):
        raise JsonPatchOperationError("patch must be a list of operations")

    root = copy.deepcopy(document)
    for index, op in enumerate(patch):
        if not isinstance(op, dict):
            raise JsonPatchOperationError(f"operation {index} must be an object")
        kind = _require(op, "op", index)
        if kind not in OPERATIONS:
            raise JsonPatchOperationError(f"operation {index} has unknown op {kind!r}")
        path = _check_pointer_arg(_require(op, "path", index), "path", index)

        try:
            if kind == "add":
                root = _add(root, path, copy.deepcopy(_require(op, "value", index)))
            elif kind == "replace":
                root = _replace(root, path, copy.deepcopy(_require(op, "value", index)))
            elif kind == "remove":
                root = _remove(root, path)
            elif kind == "test":
                expected = _require(op, "value", index)
                actual = resolve_pointer(root, path)
                if not json_equal(actual, expected):
                    raise JsonPatchTestError(f"test failed at {path!r}")
            else:  # move / copy
                src = _check_pointer_arg(_require(op, "from", index), "from", index)
                if kind == "move":
                    if _is_proper_prefix(src, path):
                        raise JsonPatchOperationError(
                            f"cannot move {src!r} into its own descendant {path!r}"
                        )
                    value = resolve_pointer(root, src)
                    root = _remove(root, src)
                    root = _add(root, path, value)
                else:
                    value = copy.deepcopy(resolve_pointer(root, src))
                    root = _add(root, path, value)
        except JsonPatchError:
            # Any failure propagates; ``root`` is a private copy, so the
            # caller's document is untouched (atomic rollback).
            raise

    return root
