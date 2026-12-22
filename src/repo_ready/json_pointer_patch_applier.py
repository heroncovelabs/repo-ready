"""Immutable RFC-6902 JSON Patch applier with RFC-6901 pointer support.

:func:`apply_patch` applies ``add``, ``remove``, ``replace`` and ``test``
operations to a JSON-like document (dicts, lists, scalars) and returns a new
document; the input document and the patch are never mutated.  Any malformed
pointer, operation or unresolvable target raises :class:`JsonPatchError`.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

SUPPORTED_OPS = frozenset({"add", "remove", "replace", "test"})
_APPEND = "-"


class JsonPatchError(ValueError):
    """Raised for invalid pointers, operations or failed patch application."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC-6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        i = raw.find("~")
        while i != -1:
            if raw[i + 1 : i + 2] not in ("0", "1"):
                raise JsonPatchError(f"invalid '~' escape in pointer: {pointer!r}")
            i = raw.find("~", i + 2)
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def escape_token(token: str) -> str:
    """Escape a single reference token for use in a pointer."""
    return token.replace("~", "~0").replace("/", "~1")


def _index(token: str, length: int, *, allow_end: bool) -> int:
    if allow_end and token == _APPEND:
        return length
    if not (token.isascii() and token.isdigit()) or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index: {token!r}")
    idx = int(token)
    if idx > (length if allow_end else length - 1):
        raise JsonPatchError(f"array index out of range: {token!r}")
    return idx


def _walk(doc: Any, tokens: Sequence[str]) -> Any:
    cur = doc
    for token in tokens:
        if isinstance(cur, dict):
            if token not in cur:
                raise JsonPatchError(f"path not found: key {token!r}")
            cur = cur[token]
        elif isinstance(cur, list):
            cur = cur[_index(token, len(cur), allow_end=False)]
        else:
            raise JsonPatchError(f"cannot traverse into scalar at {token!r}")
    return cur


def _equal(a: Any, b: Any) -> bool:
    """JSON equality: bool never equals a number, containers compare deeply."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return a == b


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_index(last, len(parent), allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add into scalar at {last!r}")
    return doc


def _remove(doc: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"path not found: key {last!r}")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_index(last, len(parent), allow_end=False)]
    else:
        raise JsonPatchError(f"cannot remove from scalar at {last!r}")
    return doc


def _replace(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(doc, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"path not found: key {last!r}")
        parent[last] = value
    elif isinstance(parent, list):
        parent[_index(last, len(parent), allow_end=False)] = value
    else:
        raise JsonPatchError(f"cannot replace in scalar at {last!r}")
    return doc


def _apply(doc: Any, operation: Mapping[str, Any]) -> Any:
    """Apply one operation, mutating ``doc`` (a private copy) in place."""
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if not isinstance(op, str) or op not in SUPPORTED_OPS:
        raise JsonPatchError(f"unsupported or missing op: {op!r}")
    if "path" not in operation:
        raise JsonPatchError(f"{op}: missing 'path'")
    tokens = parse_pointer(operation["path"])
    if op == "remove":
        return _remove(doc, tokens)
    if "value" not in operation:
        raise JsonPatchError(f"{op}: missing 'value'")
    value = copy.deepcopy(operation["value"])
    if op == "add":
        return _add(doc, tokens, value)
    if op == "replace":
        return _replace(doc, tokens, value)
    if not _equal(_walk(doc, tokens), value):
        raise JsonPatchError(f"test failed at {operation['path']!r}")
    return doc


def apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    """Apply one operation and return the new document (input untouched)."""
    return _apply(copy.deepcopy(document), operation)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply a sequence of operations atomically; return the new document."""
    if isinstance(patch, (str, bytes, Mapping)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a sequence of operations")
    result = copy.deepcopy(document)
    for operation in patch:
        result = _apply(result, operation)
    return result
