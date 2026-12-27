"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` never mutates its inputs. The patch is applied to a deep copy
of the document, so any failure leaves the caller's document untouched
(atomic rollback). Only when every operation succeeds is the result returned.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Iterable, List, Mapping, Sequence

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "JsonPatchTestFailed",
    "parse_pointer",
    "unescape_token",
    "escape_token",
    "resolve_pointer",
    "json_equal",
    "apply_patch",
]

SUPPORTED_OPS = ("add", "remove", "replace", "move", "copy", "test")
_ARRAY_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")


class JsonPatchError(Exception):
    """Base error for invalid patches and failed operations."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed JSON Pointers or unresolvable pointer targets."""


class JsonPatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match the target value."""


# --------------------------------------------------------------------------
# JSON Pointer (RFC 6901)
# --------------------------------------------------------------------------

def unescape_token(token: str) -> str:
    """Decode a reference token: ``~1`` -> ``/`` then ``~0`` -> ``~``."""
    out = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in ("0", "1"):
                raise JsonPointerError(f"invalid escape in pointer token: {token!r}")
            out.append("~" if token[i + 1] == "0" else "/")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def escape_token(token: str) -> str:
    """Encode a key for use inside a JSON Pointer (``~`` -> ``~0``, ``/`` -> ``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def parse_pointer(pointer: str) -> List[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    The empty string refers to the whole document and yields ``[]``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _array_index(token: str, container: Sequence[Any], pointer: str) -> int:
    if not _ARRAY_INDEX_RE.match(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    return int(token)


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer``; raises JsonPointerError if absent."""
    current = document
    for tok in parse_pointer(pointer):
        if isinstance(current, Mapping):
            if tok not in current:
                raise JsonPointerError(f"path not found: {pointer!r}")
            current = current[tok]
        elif isinstance(current, list):
            idx = _array_index(tok, current, pointer)
            if idx >= len(current):
                raise JsonPointerError(f"array index out of range in {pointer!r}")
            current = current[idx]
        else:
            raise JsonPointerError(f"cannot traverse scalar at {pointer!r}")
    return current


def _split_parent(document: Any, pointer: str) -> tuple[Any, str]:
    """Return (parent container, final token) for a non-root pointer.

    The parent must exist and be a dict or list; missing parents are errors.
    """
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPointerError("root pointer has no parent")
    parent_pointer = "/" + "/".join(escape_token(t) for t in tokens[:-1])
    if not tokens[:-1]:
        parent_pointer = ""
    parent = resolve_pointer(document, parent_pointer)
    if not isinstance(parent, (Mapping, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return parent, tokens[-1]


# --------------------------------------------------------------------------
# Equality (JSON semantics: booleans are not numbers)
# --------------------------------------------------------------------------

def json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality where ``true`` != ``1`` and ``false`` != ``0``."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    return False


# --------------------------------------------------------------------------
# Operations (mutate the working copy only)
# --------------------------------------------------------------------------

def _op_add(doc: Any, path: str, value: Any) -> Any:
    if path == "":
        return copy.deepcopy(value)
    parent, tok = _split_parent(doc, path)
    if isinstance(parent, list):
        if tok == "-":
            parent.append(value)
        else:
            idx = _array_index(tok, parent, path)
            if idx > len(parent):
                raise JsonPointerError(f"array index out of range in {path!r}")
            parent.insert(idx, value)
    else:
        parent[tok] = value
    return doc


def _op_remove(doc: Any, path: str) -> Any:
    if path == "":
        raise JsonPatchError("cannot remove the whole document")
    parent, tok = _split_parent(doc, path)
    if isinstance(parent, list):
        if tok == "-":
            raise JsonPointerError(f"'-' is not a valid index for remove in {path!r}")
        idx = _array_index(tok, parent, path)
        if idx >= len(parent):
            raise JsonPointerError(f"array index out of range in {path!r}")
        del parent[idx]
    else:
        if tok not in parent:
            raise JsonPointerError(f"path not found: {path!r}")
        del parent[tok]
    return doc


def _op_replace(doc: Any, path: str, value: Any) -> Any:
    if path == "":
        return copy.deepcopy(value)
    parent, tok = _split_parent(doc, path)
    if isinstance(parent, list):
        if tok == "-":
            raise JsonPointerError(f"'-' is not a valid index for replace in {path!r}")
        idx = _array_index(tok, parent, path)
        if idx >= len(parent):
            raise JsonPointerError(f"array index out of range in {path!r}")
        parent[idx] = value
    else:
        if tok not in parent:
            raise JsonPointerError(f"path not found: {path!r}")
        parent[tok] = value
    return doc


def _is_proper_prefix(prefix: str, path: str) -> bool:
    """True when ``prefix`` is a strict ancestor of ``path`` (token-wise)."""
    pre = parse_pointer(prefix)
    full = parse_pointer(path)
    return len(pre) < len(full) and full[: len(pre)] == pre


def _apply_one(doc: Any, op: Mapping[str, Any]) -> Any:
    if not isinstance(op, Mapping):
        raise JsonPatchError("each patch operation must be an object")
    name = op.get("op")
    if name not in SUPPORTED_OPS:
        raise JsonPatchError(f"unsupported operation: {name!r}")
    if "path" not in op:
        raise JsonPatchError(f"{name} operation requires 'path'")
    path = op["path"]
    parse_pointer(path)  # validate syntax early

    if name in ("add", "replace", "test"):
        if "value" not in op:
            raise JsonPatchError(f"{name} operation requires 'value'")
        value = copy.deepcopy(op["value"])

    if name == "add":
        return _op_add(doc, path, value)
    if name == "remove":
        return _op_remove(doc, path)
    if name == "replace":
        return _op_replace(doc, path, value)
    if name == "test":
        actual = resolve_pointer(doc, path)
        if not json_equal(actual, value):
            raise JsonPatchTestFailed(f"test failed at {path!r}")
        return doc

    # move / copy
    if "from" not in op:
        raise JsonPatchError(f"{name} operation requires 'from'")
    src = op["from"]
    parse_pointer(src)
    if name == "move":
        if src == path:
            return doc
        if _is_proper_prefix(src, path):
            raise JsonPatchError(f"cannot move {src!r} into its own descendant {path!r}")
        value = resolve_pointer(doc, src)
        doc = _op_remove(doc, src)
        return _op_add(doc, path, value)
    # copy
    value = copy.deepcopy(resolve_pointer(doc, src))
    return _op_add(doc, path, value)


def apply_patch(document: Any, patch: Iterable[Mapping[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input ``document`` and ``patch`` are never mutated. If any operation
    fails, a ``JsonPatchError`` (or subclass) is raised and no partial result
    is returned; the caller's document is unchanged.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for op in patch:
        working = _apply_one(working, op)
    return working
