"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` never mutates its inputs. It works on a deep copy of the
document and returns the patched copy, so any failure (including a failed
``test`` operation) leaves the caller's document untouched: the rollback is
simply discarding the working copy.

``parse_pointer`` splits a JSON Pointer into unescaped reference tokens
(``~1`` -> ``/``, ``~0`` -> ``~``) and rejects malformed escapes.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "PatchTestFailed",
    "parse_pointer",
    "apply_patch",
    "json_equal",
]

_ARRAY_INDEX = re.compile(r"^(0|[1-9][0-9]*)$")
_OPS_WITH_VALUE = frozenset({"add", "replace", "test"})
_OPS_WITH_FROM = frozenset({"move", "copy"})
_KNOWN_OPS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class JsonPatchError(Exception):
    """Base error for an invalid or failing JSON Patch."""


class JsonPointerError(JsonPatchError):
    """A JSON Pointer is syntactically invalid or does not resolve."""


class PatchTestFailed(JsonPatchError):
    """A ``test`` operation compared unequal values."""


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of a JSON Pointer (RFC 6901)."""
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
            nxt = raw[i + 1 : i + 2]
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise JsonPointerError(f"invalid escape '~{nxt}' in pointer {pointer!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality that keeps booleans distinct from numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    return a is None and b is None


def _container_index(container: list, token: str, pointer: str, *, allow_end: bool) -> int:
    if allow_end and token == "-":
        return len(container)
    if not _ARRAY_INDEX.match(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def _get_parent(doc: Any, tokens: list[str], pointer: str) -> Any:
    """Return the container addressed by all but the last token."""
    node = doc
    for token in tokens[:-1]:
        node = _step(node, token, pointer)
    return node


def _step(node: Any, token: str, pointer: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise JsonPointerError(f"missing member {token!r} in {pointer!r}")
        return node[token]
    if isinstance(node, list):
        index = _container_index(node, token, pointer, allow_end=False)
        return node[index]
    raise JsonPointerError(f"cannot traverse scalar at {token!r} in {pointer!r}")


def _resolve(doc: Any, pointer: str) -> Any:
    node = doc
    for token in parse_pointer(pointer):
        node = _step(node, token, pointer)
    return node


def _add(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = _get_parent(doc, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_container_index(parent, last, pointer, allow_end=True), value)
    else:
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return doc


def _remove(doc: Any, pointer: str) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _get_parent(doc, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"missing member {last!r} in {pointer!r}")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_container_index(parent, last, pointer, allow_end=False)]
    else:
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return doc


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = _get_parent(doc, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"missing member {last!r} in {pointer!r}")
        parent[last] = value
    elif isinstance(parent, list):
        parent[_container_index(parent, last, pointer, allow_end=False)] = value
    else:
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return doc


def _check_op(index: int, op: Any) -> None:
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation {index} is not an object")
    name = op.get("op")
    if name not in _KNOWN_OPS:
        raise JsonPatchError(f"operation {index} has unknown op {name!r}")
    if "path" not in op or not isinstance(op["path"], str):
        raise JsonPatchError(f"operation {index} ({name}) needs a string 'path'")
    if name in _OPS_WITH_VALUE and "value" not in op:
        raise JsonPatchError(f"operation {index} ({name}) needs a 'value'")
    if name in _OPS_WITH_FROM:
        if "from" not in op or not isinstance(op["from"], str):
            raise JsonPatchError(f"operation {index} ({name}) needs a string 'from'")


def _is_proper_descendant(path: str, ancestor: str) -> bool:
    a = parse_pointer(ancestor)
    p = parse_pointer(path)
    return len(p) > len(a) and p[: len(a)] == a


def _apply_one(doc: Any, index: int, op: dict) -> Any:
    name = op["op"]
    path = op["path"]
    if name == "add":
        return _add(doc, path, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(doc, path)
    if name == "replace":
        _resolve(doc, path)  # target must exist
        return _replace(doc, path, copy.deepcopy(op["value"]))
    if name == "copy":
        value = copy.deepcopy(_resolve(doc, op["from"]))
        return _add(doc, path, value)
    if name == "move":
        source = op["from"]
        if _is_proper_descendant(path, source):
            raise JsonPatchError(
                f"cannot move {source!r} into its own descendant {path!r}"
            )
        value = _resolve(doc, source)
        doc = _remove(doc, source)
        return _add(doc, path, value)
    if name == "test":
        actual = _resolve(doc, path)
        if not json_equal(actual, op["value"]):
            raise PatchTestFailed(f"test failed at {path!r}")
        return doc
    raise JsonPatchError(f"unknown op {name!r}")  # pragma: no cover - guarded by _check_op


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input ``document`` and ``patch`` are never mutated. If any operation
    fails, a :class:`JsonPatchError` (or subclass) is raised and no partial
    result is returned, so the caller's document is unchanged.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        _check_op(index, op)
        try:
            working = _apply_one(working, index, op)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index} ({op['op']}): {exc}") from exc
    return working
