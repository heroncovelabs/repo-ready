"""Apply RFC 6902 JSON Patch documents with atomic rollback.

JSON Pointers follow RFC 6901: ``~1`` decodes to ``/`` and ``~0`` decodes to
``~``; any other ``~`` sequence is rejected.  Array indices must be canonical
decimal integers (no signs, no leading zeros).  The ``-`` token addresses the
position after the last element and is only valid for ``add``.

:func:`apply_patch` never mutates its arguments.  Every operation is applied to
a private deep copy of the document, so a failure in any operation leaves the
caller's document untouched and no partial result is returned.
"""

import copy
import re
from typing import Any, List

__all__ = ["JSONPatchError", "parse_pointer", "apply_patch"]

_OPS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_TILDE_RE = re.compile(r"~(?![01])")


class JSONPatchError(ValueError):
    """Raised for malformed pointers or patches and for failed operations."""


def _unescape(token: str, pointer: str) -> str:
    if _BAD_TILDE_RE.search(token):
        raise JSONPatchError(f"invalid escape sequence in JSON Pointer {pointer!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: Any) -> List[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JSONPatchError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JSONPatchError(f"JSON Pointer must be empty or start with '/': {pointer!r}")
    return [_unescape(raw, pointer) for raw in pointer[1:].split("/")]


def _index(token: str, length: int, pointer: str, allow_end: bool) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JSONPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JSONPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _lookup(doc: Any, tokens: List[str], pointer: str) -> Any:
    node = doc
    for token in tokens:
        if isinstance(node, dict) and token in node:
            node = node[token]
        elif isinstance(node, list):
            node = node[_index(token, len(node), pointer, allow_end=False)]
        else:
            raise JSONPatchError(f"path not found: {pointer!r}")
    return node


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    return left == right


def _add(doc: Any, path: str, value: Any) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        return value
    parent = _lookup(doc, tokens[:-1], path)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_index(key, len(parent), path, allow_end=True), value)
    else:
        raise JSONPatchError(f"path not found: {path!r}")
    return doc


def _remove(doc: Any, path: str) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        raise JSONPatchError("cannot remove the document root")
    parent = _lookup(doc, tokens[:-1], path)
    key = tokens[-1]
    if isinstance(parent, dict) and key in parent:
        del parent[key]
    elif isinstance(parent, list) and key != "-":
        del parent[_index(key, len(parent), path, allow_end=False)]
    else:
        raise JSONPatchError(f"path not found: {path!r}")
    return doc


def _replace(doc: Any, path: str, value: Any) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        return value
    parent = _lookup(doc, tokens[:-1], path)
    key = tokens[-1]
    if isinstance(parent, dict) and key in parent:
        parent[key] = value
    elif isinstance(parent, list) and key != "-":
        parent[_index(key, len(parent), path, allow_end=False)] = value
    else:
        raise JSONPatchError(f"path not found: {path!r}")
    return doc


def _apply_operation(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JSONPatchError("operation must be an object")
    name = op.get("op")
    if not isinstance(name, str) or name not in _OPS:
        raise JSONPatchError(f"unknown operation {name!r}")
    path = op.get("path")
    if not isinstance(path, str):
        raise JSONPatchError("operation 'path' must be a string")

    if name in ("add", "replace", "test") and "value" not in op:
        raise JSONPatchError(f"'{name}' operation requires 'value'")
    if name in ("move", "copy"):
        source = op.get("from")
        if not isinstance(source, str):
            raise JSONPatchError(f"'{name}' operation requires a string 'from'")

    if name == "add":
        return _add(doc, path, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(doc, path)
    if name == "replace":
        return _replace(doc, path, copy.deepcopy(op["value"]))
    if name == "test":
        actual = _lookup(doc, parse_pointer(path), path)
        if not _json_equal(actual, op["value"]):
            raise JSONPatchError(f"test failed at {path!r}")
        return doc

    source_tokens = parse_pointer(source)
    target_tokens = parse_pointer(path)
    if name == "copy":
        value = copy.deepcopy(_lookup(doc, source_tokens, source))
        return _add(doc, path, value)

    # move
    if len(target_tokens) > len(source_tokens) and target_tokens[: len(source_tokens)] == source_tokens:
        raise JSONPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value = _lookup(doc, source_tokens, source)
    doc = _remove(doc, source)
    return _add(doc, path, value)


def apply_patch(document: Any, patch: Any) -> Any:
    """Return a new document with the RFC 6902 operations in ``patch`` applied.

    The inputs are not modified.  If any operation fails, a
    :class:`JSONPatchError` is raised and no result is produced.
    """
    if not isinstance(patch, list):
        raise JSONPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            working = _apply_operation(working, op)
        except JSONPatchError as exc:
            raise JSONPatchError(f"operation {index} failed: {exc}") from exc
    return working
