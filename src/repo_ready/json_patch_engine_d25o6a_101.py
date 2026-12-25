"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

``apply_patch`` never mutates its inputs. Operations are applied to a deep copy
of the document; if any operation fails the copy is discarded, so the caller
either receives the fully patched document or an exception (atomic rollback).
"""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "OPERATIONS",
    "apply_patch",
    "escape_token",
    "json_equal",
    "parse_pointer",
    "unescape_token",
    "resolve_pointer",
]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_ARRAY_INDEX = re.compile(r"^(0|[1-9][0-9]*)$")


class JsonPointerError(ValueError):
    """Raised for malformed RFC 6901 pointers or unresolvable references."""


class JsonPatchError(ValueError):
    """Raised for malformed RFC 6902 patches or failed operations."""


def escape_token(token: str) -> str:
    """Escape a reference token: ``~`` -> ``~0`` and ``/`` -> ``~1``."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token; ``~1`` -> ``/`` then ``~0`` -> ``~``."""
    out = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            nxt = token[i + 1 : i + 2]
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


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"key {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        idx = _index(token, pointer)
        if idx >= len(container):
            raise JsonPointerError(f"index {idx} out of range in {pointer!r}")
        return container[idx]
    raise JsonPointerError(f"cannot traverse scalar at {pointer!r}")


def _index(token: str, pointer: str) -> int:
    if not _ARRAY_INDEX.match(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    return int(token)


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value referenced by ``pointer`` (raises JsonPointerError)."""
    node = doc
    path = ""
    for tok in parse_pointer(pointer):
        path += "/" + escape_token(tok)
        node = _child(node, tok, path)
    return node


def json_equal(a: Any, b: Any) -> bool:
    """JSON equality: booleans never equal numbers; numbers compare by value."""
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


def _parent_and_key(doc: Any, tokens: Sequence[str], pointer: str) -> tuple[Any, str]:
    """Resolve all but the last token; return (parent container, last token)."""
    parent = doc
    path = ""
    for tok in tokens[:-1]:
        path += "/" + escape_token(tok)
        if tok == "-" and isinstance(parent, list):
            raise JsonPointerError(f"'-' is not a valid intermediate token in {pointer!r}")
        parent = _child(parent, tok, path)
    return parent, tokens[-1]


def _add(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent, key = _parent_and_key(doc, tokens, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            idx = _index(key, pointer)
            if idx > len(parent):
                raise JsonPointerError(f"index {idx} out of range for add at {pointer!r}")
            parent.insert(idx, value)
    else:
        raise JsonPointerError(f"cannot add into scalar at {pointer!r}")
    return doc


def _remove(doc: Any, pointer: str) -> tuple[Any, Any]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent, key = _parent_and_key(doc, tokens, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found for remove at {pointer!r}")
        return doc, parent.pop(key)
    if isinstance(parent, list):
        if key == "-":
            raise JsonPointerError(f"'-' cannot be removed at {pointer!r}")
        idx = _index(key, pointer)
        if idx >= len(parent):
            raise JsonPointerError(f"index {idx} out of range for remove at {pointer!r}")
        return doc, parent.pop(idx)
    raise JsonPointerError(f"cannot remove from scalar at {pointer!r}")


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent, key = _parent_and_key(doc, tokens, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found for replace at {pointer!r}")
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            raise JsonPointerError(f"'-' cannot be replaced at {pointer!r}")
        idx = _index(key, pointer)
        if idx >= len(parent):
            raise JsonPointerError(f"index {idx} out of range for replace at {pointer!r}")
        parent[idx] = value
    else:
        raise JsonPointerError(f"cannot replace inside scalar at {pointer!r}")
    return doc


def _is_proper_descendant(src: str, path: str) -> bool:
    """True when ``path`` lies strictly beneath ``src`` (token-wise).

    Escaped pointers keep ``/`` inside tokens as ``~1``, so a plain string
    prefix check on ``src + "/"`` is exact.
    """
    if path == src:
        return False
    if src == "":
        return True
    return path.startswith(src + "/")


def _require_member(op: dict, name: str, index: int) -> Any:
    if name not in op:
        raise JsonPatchError(f"operation {index} ({op.get('op')}) missing '{name}'")
    return op[name]


def _apply_one(doc: Any, op: Any, index: int) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation {index} is not an object")
    name = op.get("op")
    if name not in OPERATIONS:
        raise JsonPatchError(f"operation {index} has unknown op {name!r}")
    path = _require_member(op, "path", index)
    if not isinstance(path, str):
        raise JsonPatchError(f"operation {index} 'path' must be a string")
    try:
        if name == "add":
            return _add(doc, path, copy.deepcopy(_require_member(op, "value", index)))
        if name == "replace":
            return _replace(doc, path, copy.deepcopy(_require_member(op, "value", index)))
        if name == "remove":
            return _remove(doc, path)[0]
        if name == "copy":
            src = _require_member(op, "from", index)
            value = copy.deepcopy(resolve_pointer(doc, src))
            return _add(doc, path, value)
        if name == "move":
            src = _require_member(op, "from", index)
            if not isinstance(src, str):
                raise JsonPatchError(f"operation {index} 'from' must be a string")
            parse_pointer(src)
            if _is_proper_descendant(src, path):
                raise JsonPatchError(
                    f"operation {index} cannot move {src!r} into its own descendant {path!r}"
                )
            doc, value = _remove(doc, src)
            return _add(doc, path, value)
        # test
        expected = _require_member(op, "value", index)
        actual = resolve_pointer(doc, path)
        if not json_equal(actual, expected):
            raise JsonPatchError(f"operation {index} test failed at {path!r}")
        return doc
    except JsonPointerError as exc:
        raise JsonPatchError(f"operation {index} ({name}) failed: {exc}") from exc


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply an RFC 6902 patch to ``document`` and return the new document.

    The input document and patch are never mutated. If any operation fails a
    JsonPatchError is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    current = copy.deepcopy(document)
    for index, op in enumerate(patch):
        current = _apply_one(current, op, index)
    return current
