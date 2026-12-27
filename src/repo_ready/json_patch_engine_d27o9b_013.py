"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

The public entry point is :func:`apply_patch`, which never mutates its inputs.
It works on a deep copy of the document and only returns the result when every
operation succeeds, so any failure leaves the caller's document untouched
(atomic rollback).
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence

__all__ = [
    "PatchError",
    "PointerError",
    "parse_pointer",
    "unescape_token",
    "escape_token",
    "get_value",
    "apply_patch",
]

_OPS = ("add", "remove", "replace", "move", "copy", "test")


class PointerError(ValueError):
    """Raised for malformed JSON Pointers or pointers that do not resolve."""


class PatchError(ValueError):
    """Raised when a patch document is malformed or an operation fails."""


def escape_token(token: str) -> str:
    """Escape a reference token per RFC 6901 (``~`` -> ``~0``, ``/`` -> ``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token per RFC 6901.

    ``~1`` is decoded to ``/`` before ``~0`` is decoded to ``~``; any other
    ``~`` sequence is invalid.
    """
    out = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in "01":
                raise PointerError(f"invalid escape sequence in token {token!r}")
            out.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: Any) -> List[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    The empty string denotes the whole document and yields ``[]``. A non-empty
    pointer must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise PointerError(f"JSON Pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PointerError(f"JSON Pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(t) for t in pointer[1:].split("/")]


def _array_index(token: str, allow_dash: bool = False) -> Optional[int]:
    """Return the integer index for an array token, or None for ``-`` when allowed.

    Leading zeros, signs and non-digit characters are rejected (RFC 6901 §4).
    """
    if allow_dash and token == "-":
        return None
    if not token or not all("0" <= c <= "9" for c in token):
        raise PointerError(f"invalid array index {token!r}")
    if len(token) > 1 and token[0] == "0":
        raise PointerError(f"array index must not have leading zeros: {token!r}")
    return int(token)


def _resolve_parent(doc: Any, tokens: Sequence[str]) -> Any:
    """Walk all but the last token and return the container holding the target."""
    node = doc
    for tok in tokens[:-1]:
        node = _step(node, tok)
    return node


def _step(node: Any, tok: str) -> Any:
    if isinstance(node, dict):
        if tok not in node:
            raise PointerError(f"missing key {tok!r}")
        return node[tok]
    if isinstance(node, list):
        idx = _array_index(tok)
        if idx >= len(node):
            raise PointerError(f"array index {idx} out of range")
        return node[idx]
    raise PointerError(f"cannot traverse into scalar with token {tok!r}")


def get_value(doc: Any, pointer: str) -> Any:
    """Return the value addressed by ``pointer`` in ``doc`` (read-only)."""
    node = doc
    for tok in parse_pointer(pointer):
        node = _step(node, tok)
    return node


def _json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality where booleans never equal numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    if a is None or b is None:
        return a is b
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    return a == b


def _add(doc: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return copy.deepcopy(value)
    parent = _resolve_parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        idx = _array_index(last, allow_dash=True)
        if idx is None:
            parent.append(value)
        elif idx > len(parent):
            raise PointerError(f"array index {idx} out of range for add")
        else:
            parent.insert(idx, value)
    else:
        raise PointerError("cannot add into a scalar value")
    return doc


def _remove(doc: Any, tokens: List[str]) -> Any:
    if not tokens:
        raise PatchError("cannot remove the document root")
    parent = _resolve_parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PointerError(f"missing key {last!r} for remove")
        del parent[last]
    elif isinstance(parent, list):
        idx = _array_index(last)
        if idx >= len(parent):
            raise PointerError(f"array index {idx} out of range for remove")
        del parent[idx]
    else:
        raise PointerError("cannot remove from a scalar value")
    return doc


def _replace(doc: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return copy.deepcopy(value)
    parent = _resolve_parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PointerError(f"missing key {last!r} for replace")
        parent[last] = value
    elif isinstance(parent, list):
        idx = _array_index(last)
        if idx >= len(parent):
            raise PointerError(f"array index {idx} out of range for replace")
        parent[idx] = value
    else:
        raise PointerError("cannot replace inside a scalar value")
    return doc


def _apply_one(doc: Any, op: Dict[str, Any], index: int) -> Any:
    name = op["op"]
    if not isinstance(name, str) or name not in _OPS:
        raise PatchError(f"operation {index}: unknown op {name!r}")
    if "path" not in op or not isinstance(op["path"], str):
        raise PatchError(f"operation {index}: 'path' must be a string")
    try:
        tokens = parse_pointer(op["path"])
        if name in ("add", "replace", "test"):
            if "value" not in op:
                raise PatchError(f"operation {index}: '{name}' requires 'value'")
            value = copy.deepcopy(op["value"])
        if name in ("move", "copy"):
            if "from" not in op or not isinstance(op["from"], str):
                raise PatchError(f"operation {index}: '{name}' requires string 'from'")
            from_tokens = parse_pointer(op["from"])
            if name == "move" and _is_proper_prefix(from_tokens, tokens):
                raise PatchError(
                    f"operation {index}: cannot move {op['from']!r} into its own descendant"
                )
            if name == "copy" or name == "move":
                # Source must exist (resolve read-only).
                moved = _lookup(doc, from_tokens)
        if name == "add":
            return _add(doc, tokens, value)
        if name == "replace":
            return _replace(doc, tokens, value)
        if name == "remove":
            return _remove(doc, tokens)
        if name == "test":
            actual = _lookup(doc, tokens)
            if not _json_equal(actual, value):
                raise PatchError(f"operation {index}: test failed at {op['path']!r}")
            return doc
        if name == "copy":
            return _add(doc, tokens, copy.deepcopy(moved))
        # move
        if from_tokens == tokens:
            return doc
        doc = _remove(doc, from_tokens)
        return _add(doc, tokens, moved)
    except PointerError as exc:
        raise PatchError(f"operation {index} ({name}): {exc}") from exc


def _lookup(doc: Any, tokens: Sequence[str]) -> Any:
    node = doc
    for tok in tokens:
        node = _step(node, tok)
    return node


def _is_proper_prefix(prefix: Sequence[str], full: Sequence[str]) -> bool:
    return len(prefix) < len(full) and list(full[: len(prefix)]) == list(prefix)


def apply_patch(doc: Any, patch: Any) -> Any:
    """Apply an RFC 6902 patch to ``doc`` and return the new document.

    ``doc`` and ``patch`` are never mutated. If any operation fails, a
    :class:`PatchError` is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise PatchError("patch must be a list of operations")
    working = copy.deepcopy(doc)
    for index, op in enumerate(patch):
        if not isinstance(op, dict):
            raise PatchError(f"operation {index} must be an object")
        working = _apply_one(working, op, index)
    return working
