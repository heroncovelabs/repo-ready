"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

Public API:

* :func:`parse_pointer` - split a JSON Pointer into unescaped reference tokens
  (``~1`` -> ``/`` and ``~0`` -> ``~``; any other ``~`` sequence is rejected).
* :func:`resolve_pointer` - fetch the value a pointer refers to.
* :func:`apply_patch` - apply a list of RFC 6902 operations (``add``,
  ``remove``, ``replace``, ``move``, ``copy``, ``test``).

The caller's document and patch are never mutated.  Operations run against a
deep copy of the document, so any failure discards the partial work and the
original document is left untouched (atomic rollback).  The returned document
is a new object.

Array indices must be canonical non-negative integers (``0`` or no leading
zeros); ``-`` is accepted only as the append position of ``add``.  Moving a
location into one of its own descendants is rejected.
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
    "json_equal",
    "parse_pointer",
    "resolve_pointer",
]

_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_TILDE_RE = re.compile(r"~(?![01])")


class JsonPatchError(Exception):
    """Base class for all JSON Patch / Pointer errors."""


class JsonPointerError(JsonPatchError):
    """A JSON Pointer is malformed or does not resolve in the document."""


class PatchTestFailed(JsonPatchError):
    """A ``test`` operation found a value different from the expected one."""


class PatchOperationError(JsonPatchError):
    """An operation in the patch failed; ``index`` is its position in the patch."""

    def __init__(self, index: int, message: str) -> None:
        super().__init__(f"operation {index}: {message}")
        self.index = index


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of an RFC 6901 pointer.

    ``""`` denotes the whole document and yields ``[]``.  Every other pointer
    must start with ``/``.  A ``~`` must be followed by ``0`` or ``1``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_TILDE_RE.search(raw):
            raise JsonPointerError(f"invalid '~' escape in pointer segment {raw!r}")
        # Order matters: ~1 must be decoded before ~0 so "~01" becomes "~1".
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _index(token: str, length: int, *, allow_end: bool) -> int:
    """Validate an array index token against a list of ``length`` items."""
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    idx = int(token)
    limit = length if allow_end else length - 1
    if idx > limit:
        raise JsonPointerError(f"array index {idx} out of range (length {length})")
    return idx


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"missing key {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, len(container), allow_end=False)]
    raise JsonPointerError(f"cannot descend into {type(container).__name__} at {token!r}")


def _walk(doc: Any, tokens: list[str]) -> Any:
    node = doc
    for token in tokens:
        node = _child(node, token)
    return node


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``doc`` (raises JsonPointerError if absent)."""
    return _walk(doc, parse_pointer(pointer))


def json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality where booleans never equal numbers (``true != 1``)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return a == b


# --- low-level mutators; each returns the (possibly replaced) root document ---

def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            parent.append(value)
        else:
            parent.insert(_index(last, len(parent), allow_end=True), value)
    else:
        raise JsonPointerError(f"cannot add into {type(parent).__name__}")
    return doc


def _remove(doc: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPointerError("cannot remove the whole document")
    parent = _walk(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"missing key {last!r}")
        del parent[last]
    elif isinstance(parent, list):
        parent.pop(_index(last, len(parent), allow_end=False))
    else:
        raise JsonPointerError(f"cannot remove from {type(parent).__name__}")
    return doc


def _replace(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"missing key {last!r}")
        parent[last] = value
    elif isinstance(parent, list):
        parent[_index(last, len(parent), allow_end=False)] = value
    else:
        raise JsonPointerError(f"cannot replace inside {type(parent).__name__}")
    return doc


def _require_field(op: dict, index: int, name: str) -> Any:
    if name not in op:
        raise PatchOperationError(index, f"missing '{name}' member")
    return op[name]


def _apply_one(doc: Any, op: dict, index: int) -> Any:
    kind = op.get("op")
    if kind not in _OPERATIONS:
        raise PatchOperationError(index, f"unknown operation {kind!r}")
    path = _require_field(op, index, "path")
    if kind in ("add", "replace", "test"):
        value = copy.deepcopy(_require_field(op, index, "value"))
    if kind == "remove":
        return _remove(doc, parse_pointer(path))
    if kind == "add":
        return _add(doc, parse_pointer(path), value)
    if kind == "replace":
        tokens = parse_pointer(path)
        _walk(doc, tokens)  # target must already exist
        return _replace(doc, tokens, value)
    if kind == "test":
        actual = _walk(doc, parse_pointer(path))
        if not json_equal(actual, value):
            raise PatchTestFailed(f"test failed at {path!r}")
        return doc
    # move / copy
    src = _require_field(op, index, "from")
    src_tokens = parse_pointer(src)
    dst_tokens = parse_pointer(path)
    if kind == "move":
        if dst_tokens[: len(src_tokens)] == src_tokens and len(dst_tokens) > len(src_tokens):
            raise PatchOperationError(index, f"cannot move {src!r} into its own descendant {path!r}")
        if dst_tokens == src_tokens:
            _walk(doc, src_tokens)  # no-op, but the source must exist
            return doc
        moved = _walk(doc, src_tokens)
        doc = _remove(doc, src_tokens)
        return _add(doc, dst_tokens, moved)
    # copy
    value = copy.deepcopy(_walk(doc, src_tokens))
    return _add(doc, dst_tokens, value)


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Apply an RFC 6902 patch and return the patched document.

    The input ``document`` and ``patch`` are not modified.  If any operation
    fails, a :class:`PatchOperationError` is raised (its ``__cause__`` gives the
    specific reason, e.g. :class:`PatchTestFailed` or :class:`JsonPointerError`)
    and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    work = copy.deepcopy(document)
    for index, op in enumerate(patch):
        if not isinstance(op, dict):
            raise PatchOperationError(index, "operation must be an object")
        try:
            work = _apply_one(work, op, index)
        except PatchOperationError:
            raise
        except JsonPatchError as exc:
            raise PatchOperationError(index, str(exc)) from exc
    return work
