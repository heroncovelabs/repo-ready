"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

``apply_patch`` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy``, ``test``) to a deep copy of the document.
The caller's input is never mutated, and any failure raises
:class:`JsonPatchError` without producing a result, so the operation is
atomic: either every operation succeeds, or nothing changes.

``parse_pointer`` and ``resolve_pointer`` implement RFC 6901 pointer
parsing (``~0`` and ``~1`` escapes) and traversal over dicts and lists.
Only the standard library is used.
"""

from __future__ import annotations

import copy
from typing import Any

__all__ = [
    "JsonPatchError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
    "json_equal",
]

_MISSING = object()
_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(Exception):
    """Raised for an invalid pointer, invalid patch, or failed operation."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    ``""`` refers to the whole document and yields ``[]``. Otherwise the
    pointer must start with ``/``. ``~1`` decodes to ``/`` and ``~0`` to
    ``~``; any other ``~`` sequence is an error.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        tokens.append(_unescape(raw, pointer))
    return tokens


def _unescape(token: str, pointer: str) -> str:
    out = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in "01":
                raise JsonPatchError(f"invalid '~' escape in pointer {pointer!r}")
            out.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _list_index(token: str, container: list[Any], pointer: str, *, allow_end: bool) -> int:
    """Validate an array index token. ``-`` is only valid when ``allow_end``."""
    if allow_end and token == "-":
        return len(container)
    if not (token.isascii() and token.isdigit()) or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            return _MISSING
        return container[token]
    if isinstance(container, list):
        if not (token.isascii() and token.isdigit()) or (len(token) > 1 and token[0] == "0"):
            raise JsonPatchError(f"invalid array index {token!r} in pointer {pointer!r}")
        index = int(token)
        return container[index] if index < len(container) else _MISSING
    raise JsonPatchError(f"cannot traverse into scalar at {token!r} in pointer {pointer!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` refers to inside ``document``.

    Raises :class:`JsonPatchError` if the path does not exist. The document
    is not modified and the returned value is the original object, not a copy.
    """
    node = document
    for token in parse_pointer(pointer):
        node = _child(node, token, pointer)
        if node is _MISSING:
            raise JsonPatchError(f"path not found: {pointer!r}")
    return node


def json_equal(a: Any, b: Any) -> bool:
    """JSON value equality: booleans never equal numbers, and object key order is ignored."""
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


def _add(doc: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return copy.deepcopy(value)
    parent = resolve_pointer(doc, _join(tokens[:-1]))
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_list_index(key, parent, pointer, allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add into scalar parent of {pointer!r}")
    return doc


def _remove(doc: Any, tokens: list[str], pointer: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = resolve_pointer(doc, _join(tokens[:-1]))
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path not found: {pointer!r}")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_list_index(key, parent, pointer, allow_end=False)]
    else:
        raise JsonPatchError(f"cannot remove from scalar parent of {pointer!r}")
    return doc


def _replace(doc: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return copy.deepcopy(value)
    parent = resolve_pointer(doc, _join(tokens[:-1]))
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path not found: {pointer!r}")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_list_index(key, parent, pointer, allow_end=False)] = value
    else:
        raise JsonPatchError(f"cannot replace inside scalar parent of {pointer!r}")
    return doc


def _join(tokens: list[str]) -> str:
    return "".join("/" + _escape(t) for t in tokens)


def _is_descendant(path: str, ancestor: str) -> bool:
    """True if ``path`` lies strictly below ``ancestor`` (both are pointer strings)."""
    if ancestor == "":
        return path != ""
    return path.startswith(ancestor + "/")


def _check_object(op: Any, index: int) -> dict:
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    name = op.get("op")
    if name not in _OPS:
        raise JsonPatchError(f"operation {index} has unknown op {name!r}")
    if "path" not in op or not isinstance(op["path"], str):
        raise JsonPatchError(f"operation {index} ({name}) requires a string 'path'")
    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError(f"operation {index} ({name}) requires 'value'")
    if name in ("move", "copy"):
        if "from" not in op or not isinstance(op["from"], str):
            raise JsonPatchError(f"operation {index} ({name}) requires a string 'from'")
    return op


def _apply_one(doc: Any, op: dict, index: int) -> Any:
    name = op["op"]
    path = op["path"]
    if name == "add":
        return _add(doc, parse_pointer(path), copy.deepcopy(op["value"]), path)
    if name == "replace":
        tokens = parse_pointer(path)
        if tokens:
            resolve_pointer(doc, path)  # existence check
        return _replace(doc, tokens, copy.deepcopy(op["value"]), path)
    if name == "remove":
        tokens = parse_pointer(path)
        resolve_pointer(doc, path)
        return _remove(doc, tokens, path)
    if name == "test":
        actual = resolve_pointer(doc, path)
        if not json_equal(actual, op["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return doc
    # move / copy
    src = op["from"]
    if name == "move" and _is_descendant(path, src):
        raise JsonPatchError(f"cannot move {src!r} into its own descendant {path!r}")
    value = resolve_pointer(doc, src)
    value = copy.deepcopy(value)
    if name == "copy":
        return _add(doc, parse_pointer(path), value, path)
    # move: remove source, then add at target (target resolved after removal)
    doc = _remove(doc, parse_pointer(src), src)
    return _add(doc, parse_pointer(path), value, path)


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input ``document`` and ``patch`` are not mutated. If any operation
    fails, :class:`JsonPatchError` is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        _check_object(op, index)
        working = _apply_one(working, op, index)
    return working
