"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

``apply_patch`` never mutates its inputs.  The patch is applied to a deep copy
of the document, and the copy is only returned once every operation has
succeeded.  Any failure raises :class:`JSONPatchError` and leaves the caller's
document untouched, which gives atomic rollback without partial state.

Pointer tokens are validated strictly: array indices must be ``0`` or a
decimal number without leading zeros, ``-`` is only valid as the append
position of ``add``, and ``~`` may only appear as ``~0`` or ``~1``.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "JSONPatchError",
    "apply_patch",
    "escape_token",
    "parse_pointer",
    "unescape_token",
]

_OPS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_MISSING = object()


class JSONPatchError(Exception):
    """Raised for any invalid pointer, invalid patch, or failed operation."""


# --------------------------------------------------------------------------
# JSON Pointer (RFC 6901)
# --------------------------------------------------------------------------

def escape_token(token: str) -> str:
    """Escape a reference token: ``~`` becomes ``~0`` and ``/`` becomes ``~1``."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token, applying ``~1`` then ``~0`` as RFC 6901 requires."""
    if "~" not in token:
        return token
    out = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in "01":
                raise JSONPatchError("invalid '~' escape in JSON pointer token")
            out.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    The empty string denotes the whole document and yields ``[]``.  Any other
    pointer must begin with ``/``.
    """
    if not isinstance(pointer, str):
        raise JSONPatchError("JSON pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JSONPatchError("JSON pointer must be empty or start with '/'")
    return [unescape_token(t) for t in pointer[1:].split("/")]


def _is_index(token: str) -> bool:
    if token == "0":
        return True
    return bool(token) and token[0] in "123456789" and token.isdigit() and token.isascii()


def _check_index(token: str, length: int, *, allow_end: bool) -> int:
    if not _is_index(token):
        raise JSONPatchError("invalid array index in JSON pointer")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JSONPatchError("array index out of range")
    return index


def _json_equal(a: Any, b: Any) -> bool:
    """JSON equality where booleans never equal numbers and objects/arrays compare deeply."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if a.keys() != b.keys():
            return False
        return all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    return False


# --------------------------------------------------------------------------
# Traversal helpers operating on a (mutable, already copied) document
# --------------------------------------------------------------------------

def _resolve_parent(doc: Any, tokens: list[str]) -> tuple[Any, str]:
    """Return ``(container, last_token)`` for a non-empty token list."""
    node = doc
    for token in tokens[:-1]:
        node = _step(node, token)
    return node, tokens[-1]


def _step(node: Any, token: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise JSONPatchError("pointer target does not exist")
        return node[token]
    if isinstance(node, list):
        index = _check_index(token, len(node), allow_end=False)
        return node[index]
    raise JSONPatchError("pointer traverses a non-container value")


def _get(doc: Any, tokens: list[str]) -> Any:
    node = doc
    for token in tokens:
        node = _step(node, token)
    return node


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _resolve_parent(doc, tokens)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_check_index(key, len(parent), allow_end=True), value)
    else:
        raise JSONPatchError("add parent is not a container")
    return doc


def _remove(doc: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JSONPatchError("cannot remove the whole document")
    parent, key = _resolve_parent(doc, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise JSONPatchError("remove target does not exist")
        del parent[key]
    elif isinstance(parent, list):
        if key == "-":
            raise JSONPatchError("'-' is not a valid index for remove")
        del parent[_check_index(key, len(parent), allow_end=False)]
    else:
        raise JSONPatchError("remove parent is not a container")
    return doc


def _replace(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _resolve_parent(doc, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise JSONPatchError("replace target does not exist")
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            raise JSONPatchError("'-' is not a valid index for replace")
        parent[_check_index(key, len(parent), allow_end=False)] = value
    else:
        raise JSONPatchError("replace parent is not a container")
    return doc


def _require_str(op: Mapping[str, Any], name: str) -> str:
    if name not in op:
        raise JSONPatchError(f"operation is missing required member '{name}'")
    value = op[name]
    if not isinstance(value, str):
        raise JSONPatchError(f"operation member '{name}' must be a string")
    return value


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, Mapping):
        raise JSONPatchError("each patch operation must be an object")
    kind = op.get("op")
    if not isinstance(kind, str) or kind not in _OPS:
        raise JSONPatchError("unknown or missing patch 'op'")
    path_tokens = parse_pointer(_require_str(op, "path"))

    if kind == "add":
        if "value" not in op:
            raise JSONPatchError("'add' requires 'value'")
        return _add(doc, path_tokens, copy.deepcopy(op["value"]))

    if kind == "replace":
        if "value" not in op:
            raise JSONPatchError("'replace' requires 'value'")
        return _replace(doc, path_tokens, copy.deepcopy(op["value"]))

    if kind == "remove":
        return _remove(doc, path_tokens)

    if kind == "test":
        if "value" not in op:
            raise JSONPatchError("'test' requires 'value'")
        actual = _get(doc, path_tokens)
        if not _json_equal(actual, op["value"]):
            raise JSONPatchError("test operation failed: value mismatch")
        return doc

    # move / copy
    from_tokens = parse_pointer(_require_str(op, "from"))
    if kind == "move":
        if from_tokens == path_tokens:
            _get(doc, from_tokens)  # source must exist
            return doc
        if len(path_tokens) > len(from_tokens) and path_tokens[: len(from_tokens)] == from_tokens:
            raise JSONPatchError("cannot move a location into its own descendant")
        value = _get(doc, from_tokens)
        doc = _remove(doc, from_tokens)
        return _add(doc, path_tokens, value)

    # copy
    value = copy.deepcopy(_get(doc, from_tokens))
    return _add(doc, path_tokens, value)


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply an RFC 6902 patch and return the patched document.

    The input ``document`` and ``patch`` are never modified.  If any operation
    fails, :class:`JSONPatchError` is raised and no result is returned, so the
    caller's document is unchanged.
    """
    if not isinstance(patch, Sequence) or isinstance(patch, (str, bytes)):
        raise JSONPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for op in patch:
        result = _apply_one(result, op)
    return result
