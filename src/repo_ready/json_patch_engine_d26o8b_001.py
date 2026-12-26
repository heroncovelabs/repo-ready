"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers."""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "parse_pointer", "resolve_pointer", "apply_patch"]

_INDEX_RE = re.compile(r"(0|[1-9][0-9]*)\Z", re.ASCII)
_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised for invalid patches, pointers or failed operations."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"invalid pointer {pointer!r}: must start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw):
            raise JsonPatchError(f"invalid escape in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _index(token: str, length: int, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return length
    if not _INDEX_RE.match(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    idx = int(token)
    limit = length if allow_end else length - 1
    if idx > limit:
        raise JsonPatchError(f"array index {idx} out of range")
    return idx


def _child(node: Any, token: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise JsonPatchError(f"missing key {token!r}")
        return node[token]
    if isinstance(node, list):
        return node[_index(token, len(node), False)]
    raise JsonPatchError(f"cannot traverse into scalar with {token!r}")


def _walk(doc: Any, tokens: list[str]) -> Any:
    node = doc
    for t in tokens:
        node = _child(node, t)
    return node


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value at pointer (not a copy)."""
    return _walk(doc, parse_pointer(pointer))


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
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


def _remove(doc: Any, tokens: list[str]) -> tuple[Any, Any]:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"missing key {last!r}")
        return doc, parent.pop(last)
    if isinstance(parent, list):
        return doc, parent.pop(_index(last, len(parent), False))
    raise JsonPatchError("parent is not a container")


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(_equal(a[k], b[k]) for k in a)
        )
    if isinstance(a, list):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and all(_equal(x, y) for x, y in zip(a, b))
        )
    if isinstance(b, (dict, list)):
        return False
    if isinstance(a, (dict, list)):
        return False
    return a == b


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = op.get("op")
    if name not in _OPS:
        raise JsonPatchError(f"unknown op {name!r}")
    if "path" not in op:
        raise JsonPatchError("missing 'path'")
    path = parse_pointer(op["path"])
    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError("missing 'value'")
    src: list[str] = []
    if name in ("move", "copy"):
        if "from" not in op:
            raise JsonPatchError("missing 'from'")
        src = parse_pointer(op["from"])

    if name == "add":
        return _add(doc, path, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(doc, path)[0]
    if name == "replace":
        _walk(doc, path)  # target must exist
        if not path:
            return copy.deepcopy(op["value"])
        doc, _ = _remove(doc, path)
        return _add(doc, path, copy.deepcopy(op["value"]))
    if name == "test":
        if not _equal(_walk(doc, path), op["value"]):
            raise JsonPatchError("test failed")
        return doc
    if name == "copy":
        return _add(doc, path, copy.deepcopy(_walk(doc, src)))
    # move
    _walk(doc, src)
    if src == path:
        return doc
    if len(path) > len(src) and path[: len(src)] == src:
        raise JsonPatchError("cannot move a value into its own descendant")
    doc, value = _remove(doc, src)
    return _add(doc, path, value)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply patch atomically; return a new document, never mutating inputs."""
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list")
    work = copy.deepcopy(document)
    for i, op in enumerate(patch):
        try:
            work = _apply_one(work, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {i}: {exc}") from exc
    return work
