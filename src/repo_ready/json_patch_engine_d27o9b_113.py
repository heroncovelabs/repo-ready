"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

``apply_patch`` never mutates its inputs.  The patch is applied to a deep copy
of the document; if any operation fails, that copy is discarded and a
:class:`JsonPatchError` is raised, so the caller observes all-or-nothing
semantics (atomic rollback).

JSON Pointers are validated strictly: every ``~`` must be followed by ``0`` or
``1``, array indices must be canonical non-negative integers (no leading zeros,
no signs), and ``-`` is only accepted as the position past the end of an array
for ``add``.  ``move`` refuses to move a location into one of its own
descendants.  The ``test`` operation compares JSON values with JSON semantics,
so ``true`` does not equal ``1``.

Only the standard library is used.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "OPERATIONS",
    "apply_patch",
    "escape_token",
    "json_equal",
    "parse_pointer",
    "resolve_pointer",
    "unescape_token",
]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

_ARRAY_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")


class JsonPatchError(Exception):
    """Raised for any invalid pointer, invalid patch, or failed operation."""


def escape_token(token: str) -> str:
    """Escape a reference token per RFC 6901 (``~`` -> ``~0``, ``/`` -> ``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token; ``~1`` becomes ``/`` and ``~0`` becomes ``~``.

    Any other ``~`` sequence is an error.  Order matters: ``~01`` must decode
    to ``~1`` (not ``/``), so ``~1`` is replaced before ``~0``.
    """
    i = 0
    out: list[str] = []
    while i < len(token):
        ch = token[i]
        if ch == "~":
            nxt = token[i + 1 : i + 2]
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise JsonPatchError(f"invalid escape '~{nxt}' in pointer token {token!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: Any) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` refers to the whole document and yields ``[]``.  Any other pointer
    must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"JSON Pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"JSON Pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _is_array_index(token: str) -> bool:
    return _ARRAY_INDEX_RE.match(token) is not None


def _step(container: Any, token: str, pointer: str) -> Any:
    """Return the child of ``container`` selected by ``token`` (read-only)."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"path not found: {pointer!r} (missing key {token!r})")
        return container[token]
    if isinstance(container, list):
        if not _is_array_index(token):
            raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
        index = int(token)
        if index >= len(container):
            raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
        return container[index]
    raise JsonPatchError(f"cannot traverse into scalar value at {pointer!r}")


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` designates inside ``doc``.

    The document is not modified and the returned value is the original object
    (not a copy); callers that intend to mutate it must copy it first.
    """
    node = doc
    for token in parse_pointer(pointer):
        node = _step(node, token, pointer)
    return node


def json_equal(a: Any, b: Any) -> bool:
    """JSON value equality where booleans are distinct from numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    return a == b


def _parent_and_key(doc: Any, tokens: list[str], pointer: str) -> tuple[Any, str]:
    """Traverse to the parent container of the final token (must exist)."""
    if not tokens:
        raise JsonPatchError("operation requires a non-root path")
    parent = doc
    for token in tokens[:-1]:
        parent = _step(parent, token, pointer)
    return parent, tokens[-1]


def _add(doc: Any, path: str, value: Any) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        return value
    parent, key = _parent_and_key(doc, tokens, path)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        elif _is_array_index(key):
            index = int(key)
            if index > len(parent):
                raise JsonPatchError(f"array index {index} out of range for add at {path!r}")
            parent.insert(index, value)
        else:
            raise JsonPatchError(f"invalid array index {key!r} in {path!r}")
    else:
        raise JsonPatchError(f"cannot add into scalar parent at {path!r}")
    return doc


def _check_existing_index(parent: list, key: str, path: str) -> int:
    if not _is_array_index(key):
        raise JsonPatchError(f"invalid array index {key!r} in {path!r}")
    index = int(key)
    if index >= len(parent):
        raise JsonPatchError(f"array index {index} out of range at {path!r}")
    return index


def _remove(doc: Any, path: str) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent, key = _parent_and_key(doc, tokens, path)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path not found for remove: {path!r}")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_check_existing_index(parent, key, path)]
    else:
        raise JsonPatchError(f"cannot remove from scalar parent at {path!r}")
    return doc


def _replace(doc: Any, path: str, value: Any) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        return value
    parent, key = _parent_and_key(doc, tokens, path)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path not found for replace: {path!r}")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_check_existing_index(parent, key, path)] = value
    else:
        raise JsonPatchError(f"cannot replace inside scalar parent at {path!r}")
    return doc


def _test(doc: Any, path: str, value: Any) -> Any:
    actual = resolve_pointer(doc, path)
    if not json_equal(actual, value):
        raise JsonPatchError(f"test operation failed at {path!r}")
    return doc


def _is_proper_prefix(prefix: str, path: str) -> bool:
    """True when ``path`` lies strictly below ``prefix`` in the pointer tree."""
    return path.startswith(prefix + "/")


def _require(op: dict, name: str, index: int) -> Any:
    if name not in op:
        raise JsonPatchError(f"operation {index} ({op.get('op')!r}) is missing '{name}'")
    return op[name]


def apply_patch(document: Any, patch: list) -> Any:
    """Apply an RFC 6902 ``patch`` to ``document`` and return the new document.

    Neither ``document`` nor ``patch`` is modified.  If any operation fails, a
    :class:`JsonPatchError` is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")

    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        if not isinstance(op, dict):
            raise JsonPatchError(f"operation {index} must be an object")
        kind = op.get("op")
        if kind not in OPERATIONS:
            raise JsonPatchError(f"operation {index} has unsupported op {kind!r}")
        path = _require(op, "path", index)
        try:
            parse_pointer(path)
            if kind in ("add", "replace", "test"):
                value = copy.deepcopy(_require(op, "value", index))
                if kind == "add":
                    working = _add(working, path, value)
                elif kind == "replace":
                    working = _replace(working, path, value)
                else:
                    working = _test(working, path, value)
            elif kind == "remove":
                working = _remove(working, path)
            else:
                source = _require(op, "from", index)
                parse_pointer(source)
                if kind == "copy":
                    value = copy.deepcopy(resolve_pointer(working, source))
                    working = _add(working, path, value)
                else:  # move
                    if source == path:
                        resolve_pointer(working, source)
                    else:
                        if _is_proper_prefix(source, path):
                            raise JsonPatchError(
                                f"cannot move {source!r} into its own descendant {path!r}"
                            )
                        value = resolve_pointer(working, source)
                        working = _remove(working, source)
                        working = _add(working, path, value)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({kind}) failed: {exc}") from None
    return working
