"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 JSON Pointer support.

The public entry point is :func:`apply_patch`, which never mutates its inputs.
It works on a deep copy of the target document and only returns the patched
copy when every operation succeeded; any failure raises
:class:`JSONPatchError` and leaves the caller's document untouched.
"""

from __future__ import annotations

import copy
from typing import Any, List, Sequence

__all__ = [
    "JSONPatchError",
    "apply_patch",
    "parse_pointer",
    "escape_token",
    "unescape_token",
    "get_value",
    "json_equal",
]

_SUPPORTED_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JSONPatchError(ValueError):
    """Raised for any invalid pointer, invalid operation, or failed test."""


# ---------------------------------------------------------------------------
# RFC 6901 JSON Pointer
# ---------------------------------------------------------------------------

def unescape_token(token: str) -> str:
    """Decode one reference token: ``~1`` -> ``/`` then ``~0`` -> ``~``.

    Any ``~`` not followed by ``0`` or ``1`` is an error.
    """
    out: List[str] = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in ("0", "1"):
                raise JSONPatchError(f"invalid escape in pointer token {token!r}")
            out.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def escape_token(token: str) -> str:
    """Encode one reference token: ``~`` -> ``~0`` and ``/`` -> ``~1``."""
    return token.replace("~", "~0").replace("/", "~1")


def parse_pointer(pointer: str) -> List[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` refers to the whole document and yields ``[]``. Any non-empty
    pointer must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JSONPatchError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JSONPatchError(f"JSON Pointer must start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _parse_index(token: str, length: int, *, allow_end: bool) -> int:
    """Validate an array index token per RFC 6901 (no sign, no leading zeros)."""
    if not (token.isascii() and token.isdigit()):
        raise JSONPatchError(f"invalid array index {token!r}")
    if len(token) > 1 and token[0] == "0":
        raise JSONPatchError(f"array index has leading zero: {token!r}")
    index = int(token)
    upper = length if allow_end else length - 1
    if index > upper:
        raise JSONPatchError(f"array index {index} out of bounds (length {length})")
    return index


def _resolve_parent(doc: Any, tokens: Sequence[str]) -> Any:
    """Walk all but the last token and return the container that holds the target."""
    node = doc
    for depth, tok in enumerate(tokens[:-1]):
        node = _step(node, tok, tokens[: depth + 1])
    return node


def _step(node: Any, tok: str, path_so_far: Sequence[str]) -> Any:
    """Descend one level, raising if the child is missing."""
    if isinstance(node, dict):
        if tok not in node:
            raise JSONPatchError(f"missing path element {_fmt(path_so_far)}")
        return node[tok]
    if isinstance(node, list):
        idx = _parse_index(tok, len(node), allow_end=False)
        return node[idx]
    raise JSONPatchError(f"cannot traverse into scalar at {_fmt(path_so_far[:-1])}")


def _fmt(tokens: Sequence[str]) -> str:
    return "/" + "/".join(escape_token(t) for t in tokens) if tokens else "''"


def get_value(doc: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``doc`` (no copy). Raises if missing."""
    tokens = parse_pointer(pointer)
    node = doc
    for depth in range(len(tokens)):
        node = _step(node, tokens[depth], tokens[: depth + 1])
    return node


# ---------------------------------------------------------------------------
# JSON equality (RFC 6902 section 4.6)
# ---------------------------------------------------------------------------

def json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality where booleans never equal numbers."""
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


# ---------------------------------------------------------------------------
# Mutation primitives (operate on a working copy)
# ---------------------------------------------------------------------------

def _add(doc: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return copy.deepcopy(value)
    parent = _resolve_parent(doc, tokens)
    last = tokens[-1]
    value = copy.deepcopy(value)
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            parent.append(value)
        else:
            parent.insert(_parse_index(last, len(parent), allow_end=True), value)
    else:
        raise JSONPatchError(f"cannot add into scalar at {_fmt(tokens[:-1])}")
    return doc


def _remove(doc: Any, tokens: List[str]) -> Any:
    if not tokens:
        raise JSONPatchError("cannot remove the document root")
    parent = _resolve_parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JSONPatchError(f"remove target missing: {_fmt(tokens)}")
        del parent[last]
    elif isinstance(parent, list):
        if last == "-":
            raise JSONPatchError("'-' is not a valid index for remove")
        del parent[_parse_index(last, len(parent), allow_end=False)]
    else:
        raise JSONPatchError(f"cannot remove from scalar at {_fmt(tokens[:-1])}")
    return doc


def _replace(doc: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return copy.deepcopy(value)
    parent = _resolve_parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JSONPatchError(f"replace target missing: {_fmt(tokens)}")
        parent[last] = copy.deepcopy(value)
    elif isinstance(parent, list):
        if last == "-":
            raise JSONPatchError("'-' is not a valid index for replace")
        parent[_parse_index(last, len(parent), allow_end=False)] = copy.deepcopy(value)
    else:
        raise JSONPatchError(f"cannot replace in scalar at {_fmt(tokens[:-1])}")
    return doc


def _get_tokens(doc: Any, tokens: List[str]) -> Any:
    node = doc
    for depth in range(len(tokens)):
        node = _step(node, tokens[depth], tokens[: depth + 1])
    return node


def _require(op: dict, key: str, index: int) -> Any:
    if key not in op:
        raise JSONPatchError(f"operation {index} ({op.get('op')!r}) missing '{key}'")
    return op[key]


def _check_pointer_type(value: Any, key: str, index: int) -> str:
    if not isinstance(value, str):
        raise JSONPatchError(f"operation {index}: '{key}' must be a string")
    return value


def _is_proper_prefix(prefix: List[str], full: List[str]) -> bool:
    return len(prefix) < len(full) and full[: len(prefix)] == prefix


def _apply_one(doc: Any, op: Any, index: int) -> Any:
    if not isinstance(op, dict):
        raise JSONPatchError(f"operation {index} is not an object")
    name = _require(op, "op", index)
    if name not in _SUPPORTED_OPS:
        raise JSONPatchError(f"operation {index} has unsupported op {name!r}")
    path = _check_pointer_type(_require(op, "path", index), "path", index)
    tokens = parse_pointer(path)

    if name == "add":
        return _add(doc, tokens, _require(op, "value", index))
    if name == "replace":
        return _replace(doc, tokens, _require(op, "value", index))
    if name == "remove":
        return _remove(doc, tokens)
    if name == "test":
        expected = _require(op, "value", index)
        actual = _get_tokens(doc, tokens)
        if not json_equal(actual, expected):
            raise JSONPatchError(f"test failed at {path!r}")
        return doc

    # copy / move
    from_ptr = _check_pointer_type(_require(op, "from", index), "from", index)
    from_tokens = parse_pointer(from_ptr)
    if name == "move" and _is_proper_prefix(from_tokens, tokens):
        raise JSONPatchError(
            f"move 'from' {from_ptr!r} cannot be a prefix of 'path' {path!r}"
        )
    value = copy.deepcopy(_get_tokens(doc, from_tokens))
    if name == "copy":
        return _add(doc, tokens, value)
    doc = _remove(doc, from_tokens)
    return _add(doc, tokens, value)


def apply_patch(document: Any, patch: Sequence[Any]) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input ``document`` and ``patch`` are never mutated. If any operation
    fails, :class:`JSONPatchError` is raised and no partial result escapes,
    so the caller's document is effectively rolled back.
    """
    if not isinstance(patch, list):
        raise JSONPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        working = _apply_one(working, op, index)
    return working
