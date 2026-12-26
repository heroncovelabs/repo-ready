"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

Public API:

* :func:`parse_pointer` / :func:`unescape_token` / :func:`escape_token` --
  RFC 6901 JSON Pointer handling.
* :func:`apply_patch` -- apply a list of RFC 6902 operations to a document.
  The caller's document is never mutated.  Either every operation succeeds and
  the new document is returned, or :class:`JSONPatchError` is raised and no
  partial result escapes (the work happens on a deep copy).

Notes on strictness (beyond the RFC minimum):

* ``test`` compares JSON values strictly, so ``true`` is not equal to ``1``.
* ``remove`` and ``replace`` on the document root are rejected for ``remove``
  (there is no way to express a removed document); ``replace`` and ``add``
  on the root replace the whole document.
* A ``move`` whose ``from`` is a proper prefix of its ``path`` is rejected
  (a value cannot be moved into its own descendant).
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

__all__ = [
    "JSONPatchError",
    "JSONPointerError",
    "apply_patch",
    "escape_token",
    "json_equal",
    "parse_pointer",
    "unescape_token",
]

_OPS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_ARRAY_INDEX_CHARS = frozenset("0123456789")


class JSONPointerError(ValueError):
    """Raised for a malformed RFC 6901 pointer or an unresolvable location."""


class JSONPatchError(ValueError):
    """Raised when a patch is malformed or an operation fails.

    ``index`` is the position of the failing operation (``None`` when the
    patch itself is malformed, e.g. not a list).
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        self.index = index
        prefix = "" if index is None else f"operation {index}: "
        super().__init__(prefix + message)


# ---------------------------------------------------------------------------
# RFC 6901 JSON Pointer
# ---------------------------------------------------------------------------

def escape_token(token: str) -> str:
    """Escape a reference token: ``~`` -> ``~0`` and ``/`` -> ``~1``."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token, applying ``~1`` before ``~0`` (RFC 6901 s.4).

    Raises :class:`JSONPointerError` for any ``~`` not followed by ``0`` or ``1``.
    """
    out: list[str] = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in "01":
                raise JSONPointerError(f"invalid escape '~' in token {token!r}")
            out.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    The empty string denotes the whole document and yields ``[]``.  A
    non-empty pointer must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JSONPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JSONPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _is_array_index(token: str) -> bool:
    """RFC 6901 array index: ``0`` or a non-zero digit followed by digits."""
    if not token or not set(token) <= _ARRAY_INDEX_CHARS:
        return False
    return token == "0" or token[0] != "0"


def _parse_index(token: str, pointer: str, length: int, *, allow_end: bool) -> int:
    """Validate an array index token against a list of ``length`` items."""
    if not _is_array_index(token):
        raise JSONPointerError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = length + 1 if allow_end else length
    if index >= limit:
        raise JSONPointerError(
            f"array index {index} out of range (length {length}) in pointer {pointer!r}"
        )
    return index


def _resolve(doc: Any, tokens: Sequence[str], pointer: str) -> tuple[Any, str]:
    """Walk all but the last token; return ``(parent, last_token)``.

    With no tokens the caller must handle the root itself.
    """
    node = doc
    for tok in tokens[:-1]:
        node = _step(node, tok, pointer)
    return node, tokens[-1]


def _step(node: Any, tok: str, pointer: str) -> Any:
    if isinstance(node, Mapping):
        if tok not in node:
            raise JSONPointerError(f"key {tok!r} not found in pointer {pointer!r}")
        return node[tok]
    if isinstance(node, list):
        idx = _parse_index(tok, pointer, len(node), allow_end=False)
        return node[idx]
    raise JSONPointerError(
        f"cannot traverse into {type(node).__name__} at {tok!r} in pointer {pointer!r}"
    )


def _get(doc: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` or raise :class:`JSONPointerError`."""
    node = doc
    for tok in parse_pointer(pointer):
        node = _step(node, tok, pointer)
    return node


# ---------------------------------------------------------------------------
# Equality
# ---------------------------------------------------------------------------

def json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality where booleans never equal numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    return False


# ---------------------------------------------------------------------------
# Operations (mutate the working copy in place)
# ---------------------------------------------------------------------------

def _add(doc: Any, path: str, value: Any) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        return value
    parent, last = _resolve(doc, tokens, path)
    if isinstance(parent, Mapping):
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            parent.append(value)
        else:
            parent.insert(_parse_index(last, path, len(parent), allow_end=True), value)
    else:
        raise JSONPointerError(f"cannot add into {type(parent).__name__} in pointer {path!r}")
    return doc


def _remove(doc: Any, path: str) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        raise JSONPatchError("cannot remove the document root")
    parent, last = _resolve(doc, tokens, path)
    if isinstance(parent, Mapping):
        if last not in parent:
            raise JSONPointerError(f"key {last!r} not found in pointer {path!r}")
        del parent[last]
    elif isinstance(parent, list):
        if last == "-":
            raise JSONPointerError(f"'-' is not a valid index for remove in pointer {path!r}")
        del parent[_parse_index(last, path, len(parent), allow_end=False)]
    else:
        raise JSONPointerError(f"cannot remove from {type(parent).__name__} in pointer {path!r}")
    return doc


def _replace(doc: Any, path: str, value: Any) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        return value
    parent, last = _resolve(doc, tokens, path)
    if isinstance(parent, Mapping):
        if last not in parent:
            raise JSONPointerError(f"key {last!r} not found in pointer {path!r}")
        parent[last] = value
    elif isinstance(parent, list):
        parent[_parse_index(last, path, len(parent), allow_end=False)] = value
    else:
        raise JSONPointerError(f"cannot replace in {type(parent).__name__} in pointer {path!r}")
    return doc


def _test(doc: Any, path: str, value: Any) -> None:
    actual = _get(doc, path)
    if not json_equal(actual, value):
        raise JSONPatchError(f"test failed at {path!r}: value does not match")


def _require(op: Mapping[str, Any], index: int, key: str, types: tuple[type, ...]) -> Any:
    if key not in op:
        raise JSONPatchError(f"missing '{key}'", index)
    value = op[key]
    if not isinstance(value, types):
        raise JSONPatchError(f"'{key}' has invalid type {type(value).__name__}", index)
    return value


def _check_op_shape(op: Any, index: int) -> None:
    if not isinstance(op, Mapping):
        raise JSONPatchError("operation must be an object", index)
    name = op.get("op")
    if name not in _OPS:
        raise JSONPatchError(f"unknown or missing 'op': {name!r}", index)
    _require(op, index, "path", (str,))
    if name in ("add", "replace", "test") and "value" not in op:
        raise JSONPatchError(f"'{name}' requires 'value'", index)
    if name in ("move", "copy"):
        _require(op, index, "from", (str,))


def _is_proper_prefix(prefix: str, path: str) -> bool:
    """True when ``prefix`` addresses a strict ancestor of ``path``."""
    p_tokens = parse_pointer(prefix)
    q_tokens = parse_pointer(path)
    return len(p_tokens) < len(q_tokens) and q_tokens[: len(p_tokens)] == p_tokens


def _apply_one(doc: Any, op: Mapping[str, Any], index: int) -> Any:
    name = op["op"]
    path = op["path"]
    try:
        if name == "add":
            return _add(doc, path, copy.deepcopy(op["value"]))
        if name == "remove":
            return _remove(doc, path)
        if name == "replace":
            return _replace(doc, path, copy.deepcopy(op["value"]))
        if name == "test":
            _test(doc, path, op["value"])
            return doc
        if name == "copy":
            value = copy.deepcopy(_get(doc, op["from"]))
            return _add(doc, path, value)
        # move
        src = op["from"]
        if _is_proper_prefix(src, path):
            raise JSONPatchError(f"cannot move {src!r} into its own descendant {path!r}")
        value = _get(doc, src)
        doc = _remove(doc, src)
        return _add(doc, path, value)
    except JSONPatchError as exc:
        if exc.index is None:
            raise JSONPatchError(str(exc), index) from exc
        raise
    except JSONPointerError as exc:
        raise JSONPatchError(str(exc), index) from exc


def apply_patch(document: Any, patch: Iterable[Mapping[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the patched document.

    ``document`` and ``patch`` are not modified.  The operations run on a deep
    copy, so if any operation fails (including a failing ``test``) the error
    is raised and the caller receives no partial result; the original document
    is untouched.
    """
    if isinstance(patch, (str, bytes, Mapping)) or not isinstance(patch, Iterable):
        raise JSONPatchError("patch must be a list of operations")
    ops = list(patch)
    for index, op in enumerate(ops):
        _check_op_shape(op, index)

    working = copy.deepcopy(document)
    for index, op in enumerate(ops):
        working = _apply_one(working, op, index)
    return working
