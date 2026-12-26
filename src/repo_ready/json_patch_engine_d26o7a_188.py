"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

Pure standard library.  :func:`apply_patch` returns a new document and never
mutates the caller's input.  The patch is applied to a deep copy, so any
failure raises :class:`JsonPatchError` and leaves the original untouched
(atomic rollback).

JSON Pointer (RFC 6901):

- ``""`` addresses the whole document; otherwise a pointer starts with ``/``;
- ``~1`` unescapes to ``/`` and ``~0`` to ``~``; any other ``~`` is an error;
- array indices are ``0`` or a decimal without leading zeros; ``-`` addresses
  the position after the last element and is only valid for ``add``.

Supported operations: ``add``, ``remove``, ``replace``, ``move``, ``copy``
and ``test``.  ``test`` compares JSON values strictly: ``true`` is not equal
to ``1`` and ``1`` is equal to ``1.0``.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Iterable, List, Mapping, Sequence

__all__ = [
    "JsonPatchError",
    "PointerError",
    "parse_pointer",
    "unescape_token",
    "escape_token",
    "resolve_pointer",
    "json_equal",
    "apply_patch",
]

_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_OPS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class JsonPatchError(ValueError):
    """Raised for any invalid pointer, invalid patch or failed operation."""


class PointerError(JsonPatchError):
    """Raised for a malformed JSON Pointer (RFC 6901)."""


def escape_token(token: str) -> str:
    """Escape a reference token: ``~`` becomes ``~0`` and ``/`` becomes ``~1``."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token; ``~1`` -> ``/`` then ``~0`` -> ``~``.

    Raises :class:`PointerError` for a ``~`` not followed by ``0`` or ``1``.
    """
    if not isinstance(token, str):
        raise TypeError("reference token must be a string")
    i = 0
    out: List[str] = []
    while i < len(token):
        ch = token[i]
        if ch == "~":
            nxt = token[i + 1:i + 2]
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise PointerError(f"invalid escape '~{nxt}' in token {token!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> List[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` gives ``[]`` (the whole document).  A non-empty pointer must start
    with ``/``.  Raises :class:`PointerError` otherwise, and :class:`TypeError`
    for a non-string.
    """
    if not isinstance(pointer, str):
        raise TypeError("JSON pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PointerError(f"JSON pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _join(tokens: Iterable[str]) -> str:
    return "".join("/" + escape_token(t) for t in tokens)


def _index(token: str, seq: Sequence[Any], *, allow_end: bool = False) -> int:
    """Validate ``token`` as an array index into ``seq``."""
    if token == "-":
        if allow_end:
            return len(seq)
        raise JsonPatchError("'-' index is only valid for add")
    if not _INDEX_RE.match(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    idx = int(token)
    limit = len(seq) if allow_end else len(seq) - 1
    if idx > limit:
        raise JsonPatchError(f"array index {idx} out of range")
    return idx


def _lookup_parent(doc: Any, tokens: List[str]) -> Any:
    """Return the container addressed by all but the last token."""
    node = doc
    for depth, tok in enumerate(tokens[:-1]):
        if isinstance(node, dict):
            if tok not in node:
                raise JsonPatchError(f"missing parent {_join(tokens[:depth + 1])!r}")
            node = node[tok]
        elif isinstance(node, list):
            node = node[_index(tok, node)]
        else:
            raise JsonPatchError(f"cannot traverse scalar at {_join(tokens[:depth])!r}")
    return node


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value addressed by ``pointer``; raises JsonPatchError if absent."""
    tokens = parse_pointer(pointer)
    node = doc
    for depth, tok in enumerate(tokens):
        if isinstance(node, dict):
            if tok not in node:
                raise JsonPatchError(f"path not found: {pointer!r}")
            node = node[tok]
        elif isinstance(node, list):
            node = node[_index(tok, node)]
        else:
            raise JsonPatchError(f"cannot traverse scalar at {_join(tokens[:depth])!r}")
    return node


def json_equal(a: Any, b: Any) -> bool:
    """Strict JSON equality: booleans never equal numbers; numbers compare by value."""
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
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    return False


def _add(doc: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _lookup_parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_index(last, parent, allow_end=True), value)
    else:
        raise JsonPatchError("cannot add into a scalar")
    return doc


def _remove(doc: Any, tokens: List[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _lookup_parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"remove target missing: {_join(tokens)!r}")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_index(last, parent)]
    else:
        raise JsonPatchError("cannot remove from a scalar")
    return doc


def _replace(doc: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _lookup_parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"replace target missing: {_join(tokens)!r}")
        parent[last] = value
    elif isinstance(parent, list):
        parent[_index(last, parent)] = value
    else:
        raise JsonPatchError("cannot replace inside a scalar")
    return doc


def _get_for_test(doc: Any, tokens: List[str]) -> Any:
    node = doc
    for depth, tok in enumerate(tokens):
        if isinstance(node, dict):
            if tok not in node:
                raise JsonPatchError(f"test path missing: {_join(tokens[:depth + 1])!r}")
            node = node[tok]
        elif isinstance(node, list):
            node = node[_index(tok, node)]
        else:
            raise JsonPatchError(f"cannot traverse scalar at {_join(tokens[:depth])!r}")
    return node


def _require(op: Mapping[str, Any], key: str, index: int) -> Any:
    if key not in op:
        raise JsonPatchError(f"operation {index} ({op.get('op')!r}) missing '{key}'")
    return op[key]


def _apply_one(doc: Any, op: Any, index: int) -> Any:
    if not isinstance(op, Mapping):
        raise JsonPatchError(f"operation {index} is not an object")
    name = op.get("op")
    if name not in _OPS:
        raise JsonPatchError(f"operation {index} has unknown op {name!r}")
    path = _require(op, "path", index)
    if not isinstance(path, str):
        raise JsonPatchError(f"operation {index} path must be a string")
    tokens = parse_pointer(path)

    if name == "add":
        return _add(doc, tokens, copy.deepcopy(_require(op, "value", index)))
    if name == "replace":
        return _replace(doc, tokens, copy.deepcopy(_require(op, "value", index)))
    if name == "remove":
        return _remove(doc, tokens)
    if name == "test":
        expected = _require(op, "value", index)
        actual = _get_for_test(doc, tokens)
        if not json_equal(actual, expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return doc

    # move / copy
    src = _require(op, "from", index)
    if not isinstance(src, str):
        raise JsonPatchError(f"operation {index} from must be a string")
    src_tokens = parse_pointer(src)
    if name == "copy":
        value = copy.deepcopy(_get_for_test(doc, src_tokens))
        return _add(doc, tokens, value)
    # move
    if tokens[:len(src_tokens)] == src_tokens and len(tokens) > len(src_tokens):
        raise JsonPatchError(f"cannot move {src!r} into its own descendant {path!r}")
    value = _get_for_test(doc, src_tokens)
    doc = _remove(doc, src_tokens)
    return _add(doc, tokens, value)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input ``document`` and ``patch`` are not modified.  If any operation
    fails, :class:`JsonPatchError` is raised and no result is returned, so the
    caller never sees a partially applied patch.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for i, op in enumerate(patch):
        working = _apply_one(working, op, i)
    return working
