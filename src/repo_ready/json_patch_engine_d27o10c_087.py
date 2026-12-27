"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

The public entry point is :func:`apply_patch`. It never mutates its inputs:
the patch is applied to a deep copy of the document, and the copy is only
returned when every operation succeeds. Any failure raises
:class:`JsonPatchError` and leaves the caller's document untouched, which is
the atomic rollback behaviour.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Iterable, List, Mapping, Sequence

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "JsonPatchTestFailed",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
    "json_equal",
]

_ARRAY_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(Exception):
    """Base error for invalid patches and failed operations."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed JSON Pointers or unresolvable pointer targets."""


class JsonPatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match the target value."""


# ---------------------------------------------------------------------------
# JSON Pointer (RFC 6901)
# ---------------------------------------------------------------------------

def _unescape(token: str) -> str:
    """Unescape one reference token: ``~1`` -> ``/`` then ``~0`` -> ``~``."""
    out = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in ("0", "1"):
                raise JsonPointerError(f"invalid escape in pointer token {token!r}")
            out.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: Any) -> List[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` denotes the whole document and yields ``[]``. Any other pointer
    must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [_unescape(tok) for tok in pointer[1:].split("/")]


def _array_index(token: str, length: int, pointer: str, *, allow_end: bool = False) -> int:
    """Validate an array reference token and return it as an int."""
    if token == "-":
        if allow_end:
            return length
        raise JsonPointerError(f"'-' is not a valid existing index in {pointer!r}")
    if not _ARRAY_INDEX_RE.match(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"key {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), pointer)]
    raise JsonPointerError(f"cannot traverse scalar value at {pointer!r}")


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value addressed by ``pointer`` within ``doc``."""
    value = doc
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality that keeps booleans distinct from numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (Mapping, list)) or isinstance(b, (Mapping, list)):
        return False
    return a == b


# ---------------------------------------------------------------------------
# Mutations on the working copy
# ---------------------------------------------------------------------------

def _parent_and_key(doc: Any, tokens: Sequence[str], pointer: str):
    """Return (parent container, last token) for a non-root pointer."""
    parent = doc
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    return parent, tokens[-1]


def _add(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent, key = _parent_and_key(doc, tokens, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(key, len(parent), pointer, allow_end=True), value)
    else:
        raise JsonPointerError(f"cannot add into scalar parent of {pointer!r}")
    return doc


def _remove(doc: Any, pointer: str) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPointerError("cannot remove the document root")
    parent, key = _parent_and_key(doc, tokens, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found in {pointer!r}")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_array_index(key, len(parent), pointer)]
    else:
        raise JsonPointerError(f"cannot remove from scalar parent of {pointer!r}")
    return doc


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    # Existence check first so the error names the missing target.
    resolve_pointer(doc, pointer)
    parent, key = _parent_and_key(doc, tokens, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    else:
        parent[_array_index(key, len(parent), pointer)] = value
    return doc


def _is_proper_prefix(prefix: Sequence[str], tokens: Sequence[str]) -> bool:
    return len(prefix) < len(tokens) and list(tokens[: len(prefix)]) == list(prefix)


# ---------------------------------------------------------------------------
# Patch application
# ---------------------------------------------------------------------------

def _require_member(op: Mapping[str, Any], index: int, name: str) -> Any:
    if name not in op:
        raise JsonPatchError(f"operation {index} ({op.get('op')!r}) is missing '{name}'")
    return op[name]


def _apply_one(doc: Any, index: int, op: Any) -> Any:
    if not isinstance(op, Mapping):
        raise JsonPatchError(f"operation {index} must be an object")
    kind = op.get("op")
    if kind not in _OPERATIONS:
        raise JsonPatchError(f"operation {index} has unknown op {kind!r}")
    path = _require_member(op, index, "path")
    try:
        if kind == "add":
            return _add(doc, path, copy.deepcopy(_require_member(op, index, "value")))
        if kind == "remove":
            return _remove(doc, path)
        if kind == "replace":
            return _replace(doc, path, copy.deepcopy(_require_member(op, index, "value")))
        if kind == "copy":
            source = _require_member(op, index, "from")
            value = copy.deepcopy(resolve_pointer(doc, source))
            return _add(doc, path, value)
        if kind == "move":
            source = _require_member(op, index, "from")
            src_tokens = parse_pointer(source)
            dst_tokens = parse_pointer(path)
            if _is_proper_prefix(src_tokens, dst_tokens):
                raise JsonPatchError(
                    f"operation {index}: cannot move {source!r} into its own descendant {path!r}"
                )
            value = resolve_pointer(doc, source)
            doc = _remove(doc, source)
            return _add(doc, path, value)
        # test
        expected = _require_member(op, index, "value")
        actual = resolve_pointer(doc, path)
        if not json_equal(actual, expected):
            raise JsonPatchTestFailed(f"operation {index}: test failed at {path!r}")
        return doc
    except JsonPatchError as exc:
        if str(exc).startswith("operation "):
            raise
        raise type(exc)(f"operation {index} ({kind}): {exc}") from exc


def apply_patch(document: Any, patch: Iterable[Any]) -> Any:
    """Apply an RFC 6902 patch and return the patched document.

    The input ``document`` and ``patch`` are not modified. If any operation
    fails, a :class:`JsonPatchError` (or subclass) is raised and no partial
    result is returned, so the caller's document remains exactly as it was.
    """
    if isinstance(patch, (str, bytes, Mapping)) or not isinstance(patch, Iterable):
        raise JsonPatchError("patch must be a list of operations")
    operations = list(patch)
    working = copy.deepcopy(document)
    for index, op in enumerate(operations):
        working = _apply_one(working, index, op)
    return working
