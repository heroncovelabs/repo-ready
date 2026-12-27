"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` never mutates its inputs. The patch is applied to a deep copy
of the document; if any operation fails, that copy is discarded and the
caller sees only the exception, so the change is all-or-nothing.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPointerError",
    "JsonPatchError",
    "PatchTestFailed",
    "escape_token",
    "unescape_token",
    "parse_pointer",
    "resolve_pointer",
    "json_equal",
    "apply_patch",
]

OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_TILDE_RE = re.compile(r"~([01])")
_LONE_TILDE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """A JSON Patch document or operation is invalid or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """A JSON Pointer string is malformed or does not resolve."""


class PatchTestFailed(JsonPatchError):
    """A ``test`` operation found a value different from the expected one."""


def escape_token(token: str) -> str:
    """Escape a reference token for use inside a JSON Pointer (``~``->``~0``, ``/``->``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token; only ``~0`` and ``~1`` are valid escapes."""
    if _LONE_TILDE_RE.search(token):
        raise JsonPointerError(f"invalid escape in pointer token {token!r}")
    # Single left-to-right pass so "~01" decodes to "~1", not "/".
    return _TILDE_RE.sub(lambda m: "/" if m.group(1) == "1" else "~", token)


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"JSON Pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(t) for t in pointer[1:].split("/")]


def _array_index(token: str, length: int, allow_end: bool = False) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range (length {length})")
    return index


def _resolve_tokens(document: Any, tokens: list[str]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPointerError(f"key {token!r} not found")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(token, len(current))]
        else:
            raise JsonPointerError(f"cannot traverse into scalar at {token!r}")
    return current


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``document`` (does not copy it)."""
    return _resolve_tokens(document, parse_pointer(pointer))


def json_equal(a: Any, b: Any) -> bool:
    """JSON value equality: booleans never equal numbers, objects compare by key set."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if type(a) is not type(b):
        return False
    return a == b


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve_tokens(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(last, len(parent), allow_end=True), value)
    else:
        raise JsonPatchError("add target parent is a scalar")
    return doc


def _remove(doc: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _resolve_tokens(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"key {last!r} not found")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_array_index(last, len(parent))]
    else:
        raise JsonPatchError("remove target parent is a scalar")
    return doc


def _replace(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve_tokens(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"key {last!r} not found")
        parent[last] = value
    elif isinstance(parent, list):
        parent[_array_index(last, len(parent))] = value
    else:
        raise JsonPatchError("replace target parent is a scalar")
    return doc


def _require(op: dict[str, Any], key: str) -> Any:
    if key not in op:
        raise JsonPatchError(f"{op['op']} operation requires {key!r}")
    return op[key]


def _apply_one(doc: Any, op: dict[str, Any]) -> Any:
    name = op["op"]
    path = _require(op, "path")
    if not isinstance(path, str):
        raise JsonPatchError("'path' must be a string")
    tokens = parse_pointer(path)

    if name == "add":
        return _add(doc, tokens, copy.deepcopy(_require(op, "value")))
    if name == "replace":
        return _replace(doc, tokens, copy.deepcopy(_require(op, "value")))
    if name == "remove":
        return _remove(doc, tokens)
    if name == "test":
        expected = _require(op, "value")
        actual = _resolve_tokens(doc, tokens)
        if not json_equal(actual, expected):
            raise PatchTestFailed(f"test failed at {path!r}")
        return doc

    # move / copy
    source = _require(op, "from")
    if not isinstance(source, str):
        raise JsonPatchError("'from' must be a string")
    source_tokens = parse_pointer(source)
    if name == "copy":
        value = copy.deepcopy(_resolve_tokens(doc, source_tokens))
        return _add(doc, tokens, value)
    # move
    if len(tokens) > len(source_tokens) and tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value = _resolve_tokens(doc, source_tokens)
    doc = _remove(doc, source_tokens)
    return _add(doc, tokens, value)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The inputs are never modified. If any operation fails, a ``JsonPatchError``
    (or ``JsonPointerError``) is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    work = copy.deepcopy(document)
    for index, op in enumerate(patch):
        if not isinstance(op, dict):
            raise JsonPatchError(f"operation {index} must be an object")
        name = op.get("op")
        if name not in OPERATIONS:
            raise JsonPatchError(f"operation {index} has unknown op {name!r}")
        work = _apply_one(work, op)
    return work
