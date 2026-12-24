"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

:func:`apply_patch` never mutates its input: it works on a deep copy and
returns the patched document, or raises :class:`JsonPatchError` leaving the
caller's document untouched.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Sequence

__all__ = ["JsonPatchError", "parse_pointer", "resolve_pointer", "apply_patch"]

_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")
_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised for an invalid pointer, operation or failed patch."""


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"invalid JSON pointer: {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw) or raw.endswith("~"):
            raise JsonPatchError(f"invalid escape in JSON pointer: {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _index(token: str, length: int, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return length
    if not _INDEX_RE.match(token):
        raise JsonPatchError(f"invalid array index: {token!r}")
    idx = int(token)
    limit = length if allow_end else length - 1
    if idx > limit:
        raise JsonPatchError(f"array index out of range: {token!r}")
    return idx


def _walk(doc: Any, tokens: Sequence[str]) -> Any:
    cur = doc
    for tok in tokens:
        if isinstance(cur, dict):
            if tok not in cur:
                raise JsonPatchError(f"path not found: key {tok!r}")
            cur = cur[tok]
        elif isinstance(cur, list):
            cur = cur[_index(tok, len(cur), False)]
        else:
            raise JsonPatchError(f"cannot traverse scalar at {tok!r}")
    return cur


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value at *pointer* (not a copy)."""
    return _walk(doc, parse_pointer(pointer))


def _add(doc: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_index(last, len(parent), True), value)
    else:
        raise JsonPatchError("parent is not a container")
    return doc


def _remove(doc: Any, tokens: List[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"path not found: key {last!r}")
        return parent.pop(last)
    if isinstance(parent, list):
        return parent.pop(_index(last, len(parent), False))
    raise JsonPatchError("parent is not a container")


def _need(op: Dict[str, Any], key: str) -> Any:
    if key not in op:
        raise JsonPatchError(f"operation {op.get('op')!r} missing {key!r}")
    return op[key]


def _same(a: Any, b: Any) -> bool:
    """JSON equality: bool is distinct from numbers, recursively."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = op.get("op")
    if name not in _OPS:
        raise JsonPatchError(f"unknown operation: {name!r}")
    path = parse_pointer(_need(op, "path"))
    if name == "add":
        return _add(doc, path, copy.deepcopy(_need(op, "value")))
    if name == "remove":
        _remove(doc, path)
        return doc
    if name == "replace":
        value = copy.deepcopy(_need(op, "value"))
        _walk(doc, path)  # target must exist
        if not path:
            return value
        _remove(doc, path)
        return _add(doc, path, value)
    if name == "test":
        if not _same(_walk(doc, path), _need(op, "value")):
            raise JsonPatchError(f"test failed at {op['path']!r}")
        return doc
    src = parse_pointer(_need(op, "from"))
    if name == "copy":
        return _add(doc, path, copy.deepcopy(_walk(doc, src)))
    # move
    if src == path:
        _walk(doc, src)
        return doc
    if len(path) > len(src) and path[: len(src)] == src:
        raise JsonPatchError("cannot move a value into its own descendant")
    value = _remove(doc, src)
    return _add(doc, path, value)


def apply_patch(doc: Any, patch: Sequence[Dict[str, Any]]) -> Any:
    """Apply *patch* to a copy of *doc* atomically and return the result."""
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError("patch must be a list of operations")
    work = copy.deepcopy(doc)
    for i, op in enumerate(patch):
        try:
            work = _apply_one(work, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {i} failed: {exc}") from exc
    return work
