"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

Public API:

* ``parse_pointer`` / ``validate_pointer`` - RFC 6901 pointer parsing and validation.
* ``resolve_pointer`` - read the value at a pointer without mutating anything.
* ``apply_patch`` - apply a list of RFC 6902 operations. The caller's document is
  never mutated; the patch is applied to a deep copy and returned only if every
  operation succeeds, so any failure leaves nothing changed (atomic rollback).
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "PatchTestFailed",
    "parse_pointer",
    "validate_pointer",
    "resolve_pointer",
    "json_equal",
    "apply_patch",
]

_VALID_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(Exception):
    """Base error for any invalid or failing JSON Patch operation."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed JSON Pointers or pointers that cannot be resolved."""


class PatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match the target value."""


# --------------------------------------------------------------------------- #
# RFC 6901 JSON Pointer
# --------------------------------------------------------------------------- #

def _unescape_token(token: str) -> str:
    """Unescape a reference token: ``~1`` -> ``/`` then ``~0`` -> ``~``.

    The order matters: ``~01`` must decode to ``~1`` (not ``/``).
    """
    out = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in ("0", "1"):
                raise JsonPointerError(f"invalid escape '~' in token {token!r}")
            out.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def escape_token(token: str) -> str:
    """Escape a raw key for use as an RFC 6901 reference token."""
    return token.replace("~", "~0").replace("/", "~1")


def parse_pointer(pointer: str) -> List[str]:
    """Parse an RFC 6901 pointer into unescaped reference tokens.

    ``""`` denotes the whole document and yields ``[]``. Any non-empty pointer
    must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [_unescape_token(t) for t in pointer[1:].split("/")]


def validate_pointer(pointer: str) -> None:
    """Raise ``JsonPointerError`` if ``pointer`` is not a well-formed RFC 6901 pointer."""
    parse_pointer(pointer)


def _is_array_index(token: str) -> bool:
    """True for canonical array indices: ``0`` or digits without leading zeros."""
    if token == "0":
        return True
    return token.isdigit() and token.isascii() and not token.startswith("0")


def _array_index(token: str, pointer: str, length: int, allow_end: bool) -> int:
    if not _is_array_index(token):
        raise JsonPointerError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPointerError(
            f"array index {index} out of range in pointer {pointer!r} (length {length})"
        )
    return index


def _step(container: Any, token: str, pointer: str) -> Any:
    """Return the child of ``container`` addressed by ``token`` (read-only)."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"key {token!r} not found in pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, pointer, len(container), allow_end=False)]
    raise JsonPointerError(
        f"cannot traverse into {type(container).__name__} in pointer {pointer!r}"
    )


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` within ``document`` without mutating it."""
    node = document
    for token in parse_pointer(pointer):
        node = _step(node, token, pointer)
    return node


def _resolve_parent(document: Any, tokens: List[str], pointer: str) -> Any:
    node = document
    for token in tokens[:-1]:
        node = _step(node, token, pointer)
    return node


# --------------------------------------------------------------------------- #
# Equality
# --------------------------------------------------------------------------- #

def json_equal(a: Any, b: Any) -> bool:
    """JSON value equality: booleans are never equal to numbers (``True != 1``)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


# --------------------------------------------------------------------------- #
# RFC 6902 operations (applied in place to a private working copy)
# --------------------------------------------------------------------------- #

def _require_member(op: Dict[str, Any], name: str) -> Any:
    if name not in op:
        raise JsonPatchError(f"operation {op.get('op')!r} requires member {name!r}")
    return op[name]


def _add(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return copy.deepcopy(value)
    parent = _resolve_parent(doc, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(last, pointer, len(parent), allow_end=True), value)
    else:
        raise JsonPointerError(f"cannot add into {type(parent).__name__} at {pointer!r}")
    return doc


def _remove(doc: Any, pointer: str) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _resolve_parent(doc, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"key {last!r} not found at {pointer!r}")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_array_index(last, pointer, len(parent), allow_end=False)]
    else:
        raise JsonPointerError(f"cannot remove from {type(parent).__name__} at {pointer!r}")
    return doc


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return copy.deepcopy(value)
    parent = _resolve_parent(doc, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"key {last!r} not found at {pointer!r}")
        parent[last] = value
    elif isinstance(parent, list):
        parent[_array_index(last, pointer, len(parent), allow_end=False)] = value
    else:
        raise JsonPointerError(f"cannot replace in {type(parent).__name__} at {pointer!r}")
    return doc


def _test(doc: Any, pointer: str, value: Any) -> None:
    actual = resolve_pointer(doc, pointer)
    if not json_equal(actual, value):
        raise PatchTestFailed(f"test failed at {pointer!r}: {actual!r} != {value!r}")


def _is_proper_prefix(prefix: str, pointer: str) -> bool:
    """True when ``pointer`` lies strictly inside the location ``prefix``."""
    return pointer.startswith(prefix + "/")


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation must be an object, got {type(op).__name__}")
    kind = op.get("op")
    if kind not in _VALID_OPS:
        raise JsonPatchError(f"unknown or missing operation {kind!r}")
    path = _require_member(op, "path")
    if not isinstance(path, str):
        raise JsonPatchError("'path' must be a string")
    validate_pointer(path)

    if kind == "add":
        return _add(doc, path, _require_member(op, "value"))
    if kind == "remove":
        return _remove(doc, path)
    if kind == "replace":
        return _replace(doc, path, _require_member(op, "value"))
    if kind == "test":
        _test(doc, path, _require_member(op, "value"))
        return doc

    # move / copy need a source location
    source = _require_member(op, "from")
    if not isinstance(source, str):
        raise JsonPatchError("'from' must be a string")
    validate_pointer(source)

    if kind == "copy":
        value = copy.deepcopy(resolve_pointer(doc, source))
        return _add(doc, path, value)

    # kind == "move"
    if source == path:
        resolve_pointer(doc, source)  # the source must still exist
        return doc
    if _is_proper_prefix(source, path):
        raise JsonPatchError(
            f"cannot move {source!r} into its own descendant {path!r}"
        )
    value = resolve_pointer(doc, source)
    doc = _remove(doc, source)
    return _add(doc, path, value)


def apply_patch(document: Any, patch: Sequence[Dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the patched document.

    The input ``document`` and ``patch`` are never mutated. Operations run on a
    deep copy; if any operation fails, a ``JsonPatchError`` is raised and no
    partial result escapes (atomic rollback).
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
