"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

The input document is never mutated: patches are applied to a deep copy and
the copy is returned only when every operation succeeds. Any failure raises
``JsonPatchError`` and leaves the caller's document untouched.
"""

from __future__ import annotations

import copy
from typing import Any, Iterable, List, Tuple

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "parse_pointer",
    "format_pointer",
    "resolve_pointer",
    "apply_patch",
    "SUPPORTED_OPS",
]

SUPPORTED_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(Exception):
    """Raised when a patch document or operation is invalid."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer string is malformed or does not resolve."""


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    ``""`` denotes the whole document and yields ``[]``. Any other pointer must
    start with ``/``. ``~1`` decodes to ``/`` and ``~0`` to ``~``; any other
    ``~`` sequence is invalid.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        tokens.append(_unescape(raw, pointer))
    return tokens


def _unescape(raw: str, pointer: str) -> str:
    out = []
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch == "~":
            nxt = raw[i + 1] if i + 1 < len(raw) else ""
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise JsonPointerError(f"invalid '~' escape in pointer {pointer!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def format_pointer(tokens: Iterable[str]) -> str:
    """Build an RFC 6901 pointer string from unescaped tokens."""
    return "".join("/" + str(t).replace("~", "~0").replace("/", "~1") for t in tokens)


def _array_index(token: str, pointer: str) -> int:
    if not (token.isascii() and token.isdigit()):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    if len(token) > 1 and token[0] == "0":
        raise JsonPointerError(f"array index has leading zero {token!r} in {pointer!r}")
    return int(token)


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` within ``doc``; raise if it is missing."""
    node = doc
    for token in parse_pointer(pointer):
        if isinstance(node, dict):
            if token not in node:
                raise JsonPointerError(f"path not found: {pointer!r}")
            node = node[token]
        elif isinstance(node, list):
            idx = _array_index(token, pointer)
            if idx >= len(node):
                raise JsonPointerError(f"array index out of range in {pointer!r}")
            node = node[idx]
        else:
            raise JsonPointerError(f"cannot traverse scalar in {pointer!r}")
    return node


def _split_parent(tokens: List[str], pointer: str) -> Tuple[Any, str]:
    if not tokens:
        raise JsonPointerError("operation requires a non-root path")
    return tokens[:-1], tokens[-1]


def _json_equal(a: Any, b: Any) -> bool:
    """Equality that keeps JSON booleans distinct from numbers (True != 1)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return a == b


def _container_for(doc: Any, parent_tokens: List[str], pointer: str) -> Any:
    """Resolve the parent container of a location, requiring it to exist."""
    if not parent_tokens:
        return doc
    parent = resolve_pointer(doc, format_pointer(parent_tokens))
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return parent


def _add(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return copy.deepcopy(value)
    parent_tokens, key = _split_parent(tokens, pointer)
    parent = _container_for(doc, parent_tokens, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    else:
        if key == "-":
            parent.append(value)
        else:
            idx = _array_index(key, pointer)
            if idx > len(parent):
                raise JsonPointerError(f"array index out of range in {pointer!r}")
            parent.insert(idx, value)
    return doc


def _remove(doc: Any, pointer: str) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent_tokens, key = _split_parent(tokens, pointer)
    parent = _container_for(doc, parent_tokens, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"path not found: {pointer!r}")
        del parent[key]
    else:
        idx = _array_index(key, pointer)
        if idx >= len(parent):
            raise JsonPointerError(f"array index out of range in {pointer!r}")
        del parent[idx]
    return doc


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return copy.deepcopy(value)
    parent_tokens, key = _split_parent(tokens, pointer)
    parent = _container_for(doc, parent_tokens, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"path not found: {pointer!r}")
        parent[key] = value
    else:
        idx = _array_index(key, pointer)
        if idx >= len(parent):
            raise JsonPointerError(f"array index out of range in {pointer!r}")
        parent[idx] = value
    return doc


def _require(op: dict, name: str, index: int) -> Any:
    if name not in op:
        raise JsonPatchError(f"operation {index} ({op.get('op')!r}) missing '{name}'")
    return op[name]


def _is_prefix(prefix: List[str], tokens: List[str]) -> bool:
    return len(prefix) < len(tokens) and tokens[: len(prefix)] == prefix


def apply_patch(doc: Any, patch: Any) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    ``doc`` is not modified. If any operation fails, a ``JsonPatchError`` (or
    ``JsonPointerError``) is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    work = copy.deepcopy(doc)
    for index, op in enumerate(patch):
        if not isinstance(op, dict):
            raise JsonPatchError(f"operation {index} must be an object")
        name = op.get("op")
        if name not in SUPPORTED_OPS:
            raise JsonPatchError(f"operation {index} has unsupported op {name!r}")
        path = _require(op, "path", index)
        if name == "add":
            work = _add(work, path, copy.deepcopy(_require(op, "value", index)))
        elif name == "replace":
            work = _replace(work, path, copy.deepcopy(_require(op, "value", index)))
        elif name == "remove":
            work = _remove(work, path)
        elif name == "test":
            expected = _require(op, "value", index)
            actual = resolve_pointer(work, path)
            if not _json_equal(actual, expected):
                raise JsonPatchError(f"test failed at {path!r}")
        elif name in ("copy", "move"):
            source = _require(op, "from", index)
            src_tokens = parse_pointer(source)
            dst_tokens = parse_pointer(path)
            if name == "move" and _is_prefix(src_tokens, dst_tokens):
                raise JsonPatchError(
                    f"cannot move {source!r} into its own descendant {path!r}"
                )
            value = copy.deepcopy(resolve_pointer(work, source))
            if name == "move":
                work = _remove(work, source)
            work = _add(work, path, value)
    return work
