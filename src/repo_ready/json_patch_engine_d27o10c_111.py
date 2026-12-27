"""RFC 6902 JSON Patch applier with atomic semantics and RFC 6901 pointers.

Public API
----------
``parse_pointer(pointer)``
    Split a JSON Pointer into unescaped reference tokens.  ``~1`` decodes to
    ``/`` and ``~0`` to ``~``, in one left-to-right pass so ``~01`` becomes
    ``~1``.  Any other ``~``
    sequence, or a pointer that does not start with ``/`` (except the empty
    root pointer), raises :class:`JsonPointerError`.
``resolve(document, pointer)``
    Return the value a pointer references.  Traversal never mutates input.
``apply_patch(document, patch)``
    Apply a list of RFC 6902 operations and return a new document.  The input
    document and patch are never modified.  The operations run against a deep
    copy, so if any operation fails the caller gets a :class:`JsonPatchError`
    and no partial result: the original document is untouched (atomic
    rollback).

Validation beyond the RFC's minimum:

* Array indices must be ``0`` or a decimal integer without leading zeros.
  ``add`` may use ``-`` (append) and may target ``len(array)``; every other
  operation must target an existing element.
* A pointer's parent must exist; missing parents are an error rather than
  being created.
* ``move`` (and ``copy``) refuse a source that is a proper prefix of the
  destination, i.e. moving a value into its own descendant.  ``move`` onto
  its own location is a no-op.
* ``test`` compares JSON values strictly: booleans never equal numbers, while
  numbers compare by value and objects/arrays compare recursively.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, List

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "OPERATIONS",
    "apply_patch",
    "json_equal",
    "parse_pointer",
    "resolve",
]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

_ARRAY_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")


class JsonPointerError(ValueError):
    """Raised for a malformed JSON Pointer or one that cannot be resolved."""


class JsonPatchError(ValueError):
    """Raised for a malformed patch or a failed operation.

    ``index`` is the zero-based position of the failing operation (``None``
    when the patch itself is malformed) and ``op`` the operation name.
    """

    def __init__(self, message: str, index: int | None = None, op: str | None = None):
        prefix = "" if index is None else f"operation {index} ({op}): "
        super().__init__(prefix + message)
        self.index = index
        self.op = op


# --------------------------------------------------------------------------
# JSON Pointer (RFC 6901)
# --------------------------------------------------------------------------

def _unescape(token: str) -> str:
    out: List[str] = []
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
                raise JsonPointerError(f"invalid escape '~{nxt}' in token {token!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> List[str]:
    """Return the unescaped reference tokens of a JSON Pointer."""
    if not isinstance(pointer, str):
        raise JsonPointerError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [_unescape(tok) for tok in pointer[1:].split("/")]


def _index(token: str, pointer: str) -> int:
    if not _ARRAY_INDEX_RE.match(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    return int(token)


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        idx = _index(token, pointer)
        if idx >= len(container):
            raise JsonPointerError(f"array index {idx} out of range in {pointer!r}")
        return container[idx]
    raise JsonPointerError(f"cannot descend into scalar at {pointer!r}")


def resolve(document: Any, pointer: str) -> Any:
    """Return the value referenced by ``pointer`` within ``document``."""
    current = document
    for token in parse_pointer(pointer):
        current = _child(current, token, pointer)
    return current


def _parent_and_key(document: Any, pointer: str) -> tuple[Any, str]:
    """Return (parent container, final token) for a non-root pointer."""
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPointerError("root pointer has no parent")
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    return parent, tokens[-1]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def json_equal(a: Any, b: Any) -> bool:
    """Strict JSON equality: booleans never equal numbers."""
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


def _is_prefix(prefix: str, pointer: str) -> bool:
    """True when ``prefix`` is a proper ancestor pointer of ``pointer``."""
    p_tokens = parse_pointer(prefix)
    q_tokens = parse_pointer(pointer)
    return len(p_tokens) < len(q_tokens) and q_tokens[: len(p_tokens)] == p_tokens


def _add(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, key = _parent_and_key(document, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            idx = _index(key, pointer)
            if idx > len(parent):
                raise JsonPointerError(f"array index {idx} out of range in {pointer!r}")
            parent.insert(idx, value)
    else:
        raise JsonPointerError(f"cannot add into scalar at {pointer!r}")
    return document


def _remove(document: Any, pointer: str) -> tuple[Any, Any]:
    """Remove and return (new_document, removed_value)."""
    if pointer == "":
        raise JsonPointerError("cannot remove the root document")
    parent, key = _parent_and_key(document, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found in {pointer!r}")
        return document, parent.pop(key)
    if isinstance(parent, list):
        if key == "-":
            raise JsonPointerError("'-' is not a valid index for remove")
        idx = _index(key, pointer)
        if idx >= len(parent):
            raise JsonPointerError(f"array index {idx} out of range in {pointer!r}")
        return document, parent.pop(idx)
    raise JsonPointerError(f"cannot remove from scalar at {pointer!r}")


def _replace(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, key = _parent_and_key(document, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found in {pointer!r}")
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            raise JsonPointerError("'-' is not a valid index for replace")
        idx = _index(key, pointer)
        if idx >= len(parent):
            raise JsonPointerError(f"array index {idx} out of range in {pointer!r}")
        parent[idx] = value
    else:
        raise JsonPointerError(f"cannot replace inside scalar at {pointer!r}")
    return document


# --------------------------------------------------------------------------
# Patch application
# --------------------------------------------------------------------------

def _validate_op(index: int, op: Any) -> None:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object", index)
    name = op.get("op")
    if name not in OPERATIONS:
        raise JsonPatchError(f"unknown or missing 'op': {name!r}", index, str(name))
    if not isinstance(op.get("path"), str):
        raise JsonPatchError("'path' must be a string", index, name)
    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError("missing 'value'", index, name)
    if name in ("move", "copy"):
        if not isinstance(op.get("from"), str):
            raise JsonPatchError("'from' must be a string", index, name)


def _apply_one(doc: Any, op: Dict[str, Any]) -> Any:
    name = op["op"]
    path = op["path"]
    if name == "add":
        return _add(doc, path, copy.deepcopy(op["value"]))
    if name == "replace":
        return _replace(doc, path, copy.deepcopy(op["value"]))
    if name == "remove":
        doc, _ = _remove(doc, path)
        return doc
    if name == "test":
        actual = resolve(doc, path)
        if not json_equal(actual, op["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return doc
    src = op["from"]
    if name == "copy":
        value = copy.deepcopy(resolve(doc, src))
        return _add(doc, path, value)
    # move
    if src == path:
        resolve(doc, src)  # the source must exist
        return doc
    if _is_prefix(src, path):
        raise JsonPatchError(f"cannot move {src!r} into its own descendant {path!r}")
    value = resolve(doc, src)
    doc, _ = _remove(doc, src)
    return _add(doc, path, value)


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply an RFC 6902 patch and return the patched copy.

    Atomic: the input is never mutated, and if any operation fails a
    :class:`JsonPatchError` is raised with no partial result returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    for index, op in enumerate(patch):
        _validate_op(index, op)

    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            working = _apply_one(working, op)
        except JsonPatchError as exc:
            if exc.index is None:
                raise JsonPatchError(str(exc), index, op["op"]) from exc
            raise
        except JsonPointerError as exc:
            raise JsonPatchError(str(exc), index, op["op"]) from exc
    return working
