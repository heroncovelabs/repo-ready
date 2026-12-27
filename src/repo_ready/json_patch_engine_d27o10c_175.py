"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

``apply_patch(document, patch)`` returns a new document with every operation
applied in order.  The caller's ``document`` is never mutated: all work is done
on a deep copy, so any failure (bad pointer, missing parent, failed ``test``
operation, malformed operation object, ...) raises ``JsonPatchError`` and the
caller simply keeps the original value -- there is no partial state to roll
back.

Supported operations: ``add``, ``remove``, ``replace``, ``move``, ``copy``,
``test``.  JSON Pointers (RFC 6901) use ``~1`` for ``/`` and ``~0`` for ``~``;
any other ``~`` sequence is rejected.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Sequence

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "PatchTestFailed",
    "parse_pointer",
    "resolve_pointer",
    "apply_patch",
]

_ARRAY_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class JsonPatchError(Exception):
    """Base error for any invalid patch or pointer; document is left untouched."""


class JsonPointerError(JsonPatchError):
    """A JSON Pointer is syntactically invalid or does not resolve."""


class PatchTestFailed(JsonPatchError):
    """A ``test`` operation compared unequal values."""


# ---------------------------------------------------------------- pointers

def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    ``""`` denotes the whole document and yields ``[]``.  Non-empty pointers
    must begin with ``/``.  ``~1`` is decoded to ``/`` and ``~0`` to ``~``
    (in that order, so ``~01`` becomes ``~1``).  Any other ``~`` sequence is
    an error.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, not {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw) or raw.endswith("~"):
            raise JsonPointerError(f"invalid escape sequence in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, container: list[Any], pointer: str, *, allow_end: bool) -> int:
    if not _ARRAY_INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def _step(container: Any, token: str, pointer: str) -> Any:
    """Return the child of ``container`` addressed by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"key {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, pointer, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into scalar at {pointer!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` (raises ``JsonPointerError`` if absent)."""
    return _resolve_tokens(document, parse_pointer(pointer), pointer)


def _resolve_tokens(document: Any, tokens: Sequence[str], pointer: str) -> Any:
    current = document
    for token in tokens:
        current = _step(current, token, pointer)
    return current


def _split_parent(pointer: str) -> tuple[list[str], str]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPointerError("operation requires a non-root pointer")
    return tokens[:-1], tokens[-1]


def _is_proper_descendant(path: str, ancestor: str) -> bool:
    """True if ``path`` lies strictly beneath ``ancestor``."""
    return path != ancestor and path.startswith(ancestor + "/")


# ---------------------------------------------------------------- equality

def _json_equal(a: Any, b: Any) -> bool:
    """JSON equality: booleans never equal numbers; containers compare deeply."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if type(a) is not type(b):
        return False
    return a == b


# ---------------------------------------------------------------- operations

def _add(doc: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return copy.deepcopy(value)
    parent_tokens, last = _split_parent(pointer)
    parent = _resolve_tokens(doc, parent_tokens, pointer)
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(last, parent, pointer, allow_end=True), value)
    else:
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return doc


def _remove(doc: Any, pointer: str) -> tuple[Any, Any]:
    parent_tokens, last = _split_parent(pointer)
    parent = _resolve_tokens(doc, parent_tokens, pointer)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"cannot remove missing key {pointer!r}")
        return doc, parent.pop(last)
    if isinstance(parent, list):
        index = _array_index(last, parent, pointer, allow_end=False)
        return doc, parent.pop(index)
    raise JsonPointerError(f"parent of {pointer!r} is not a container")


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return copy.deepcopy(value)
    parent_tokens, last = _split_parent(pointer)
    parent = _resolve_tokens(doc, parent_tokens, pointer)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"cannot replace missing key {pointer!r}")
        parent[last] = value
    elif isinstance(parent, list):
        parent[_array_index(last, parent, pointer, allow_end=False)] = value
    else:
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return doc


def _require_member(op: dict, name: str) -> Any:
    if name not in op:
        raise JsonPatchError(f"operation {op.get('op')!r} requires member {name!r}")
    if name in ("path", "from") and not isinstance(op[name], str):
        raise JsonPatchError(f"member {name!r} must be a string")
    return op[name]


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("each patch operation must be an object")
    kind = op.get("op")
    if kind not in _OPERATIONS:
        raise JsonPatchError(f"unsupported operation {kind!r}")
    path = _require_member(op, "path")

    if kind == "add":
        return _add(doc, path, copy.deepcopy(_require_member(op, "value")))
    if kind == "replace":
        return _replace(doc, path, copy.deepcopy(_require_member(op, "value")))
    if kind == "remove":
        if path == "":
            raise JsonPatchError("cannot remove the document root")
        doc, _ = _remove(doc, path)
        return doc
    if kind == "test":
        expected = _require_member(op, "value")
        actual = resolve_pointer(doc, path)
        if not _json_equal(actual, expected):
            raise PatchTestFailed(f"test failed at {path!r}")
        return doc

    # move / copy
    source = _require_member(op, "from")
    if kind == "copy":
        value = copy.deepcopy(resolve_pointer(doc, source))
        return _add(doc, path, value)
    # move
    if source == "":
        raise JsonPatchError("cannot move the document root")
    if _is_proper_descendant(path, source):
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    doc, value = _remove(doc, source)
    return _add(doc, path, value)


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply an RFC 6902 patch and return the resulting document.

    The input ``document`` and ``patch`` are not modified.  If any operation
    fails, a ``JsonPatchError`` (or subclass) is raised and no result is
    returned, so the caller's data is never left half-patched.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for op in patch:
        working = _apply_one(working, op)
    return working
