"""RFC 6902 JSON Patch applier with RFC 6901 pointers and atomic rollback.

:func:`apply_patch` never mutates its input: it works on a deep copy and
returns it only if every operation succeeds, otherwise it raises
:class:`JsonPatchError` and the caller's document is untouched.
"""

from __future__ import annotations

import copy
from typing import Any

_OPS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class JsonPatchError(ValueError):
    """Raised for malformed pointers/patches or failed operations."""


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
        i = raw.find("~")
        while i != -1:
            if raw[i + 1 : i + 2] not in ("0", "1"):
                raise JsonPatchError(f"invalid escape in pointer {pointer!r}")
            i = raw.find("~", i + 2)
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _index(token: str, length: int, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return length
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r}")
    idx = int(token)
    if idx > length or (idx == length and not allow_end):
        raise JsonPatchError(f"array index {token!r} out of range")
    return idx


def _walk(doc: Any, tokens: list[str]) -> Any:
    cur = doc
    for tok in tokens:
        if isinstance(cur, dict):
            if tok not in cur:
                raise JsonPatchError(f"missing key {tok!r}")
            cur = cur[tok]
        elif isinstance(cur, list):
            cur = cur[_index(tok, len(cur), False)]
        else:
            raise JsonPatchError(f"cannot traverse into scalar at {tok!r}")
    return cur


def resolve(doc: Any, pointer: str) -> Any:
    """Return a deep copy of the value at ``pointer`` (input is not mutated)."""
    return copy.deepcopy(_walk(doc, parse_pointer(pointer)))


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
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return a == b


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("patch operation must be an object")
    name = op.get("op")
    if name not in _OPS:
        raise JsonPatchError(f"unknown operation {name!r}")
    if "path" not in op:
        raise JsonPatchError("operation missing 'path'")
    tokens = parse_pointer(op["path"])
    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError(f"{name} requires 'value'")
    if name in ("move", "copy") and "from" not in op:
        raise JsonPatchError(f"{name} requires 'from'")

    if name == "add":
        return _add(doc, tokens, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(doc, tokens)[0]
    if name == "replace":
        _walk(doc, tokens)  # target must exist
        if not tokens:
            return copy.deepcopy(op["value"])
        doc, _ = _remove(doc, tokens)
        return _add(doc, tokens, copy.deepcopy(op["value"]))
    if name == "test":
        if not _equal(_walk(doc, tokens), op["value"]):
            raise JsonPatchError(f"test failed at {op['path']!r}")
        return doc
    src = parse_pointer(op["from"])
    if name == "copy":
        return _add(doc, tokens, copy.deepcopy(_walk(doc, src)))
    # move
    if len(tokens) > len(src) and tokens[: len(src)] == src:
        raise JsonPatchError("cannot move a value into its own descendant")
    _walk(doc, src)
    if src == tokens:
        return doc
    doc, value = _remove(doc, src)
    return _add(doc, tokens, value)


def apply_patch(doc: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` atomically; return a new document, input unchanged."""
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list")
    work = copy.deepcopy(doc)
    for i, op in enumerate(patch):
        try:
            work = _apply_one(work, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {i}: {exc}") from exc
    return work
