"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

Public API
----------
``parse_pointer(pointer)``
    Validate an RFC 6901 JSON Pointer and return its unescaped reference
    tokens.  ``~1`` decodes to ``/`` and ``~0`` to ``~`` (in that order, so
    ``~01`` decodes to ``~1``).  Any other ``~`` sequence is an error.
``apply_patch(document, patch)``
    Apply a list of RFC 6902 operations (``add``, ``remove``, ``replace``,
    ``move``, ``copy``, ``test``) and return the patched document.  The caller's
    document is never mutated: the patch runs on a deep copy and the copy is
    returned only if every operation succeeds.  Any failure raises
    :class:`JsonPatchError` and leaves nothing changed.

Array indices must be canonical decimal integers (no sign, no leading zeros)
within bounds; ``-`` is accepted only as the append position of ``add``.
A ``move`` may not place a location inside its own source.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "parse_pointer", "apply_patch"]

_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised for any invalid pointer, invalid patch or failed operation."""


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of an RFC 6901 pointer.

    The empty string refers to the whole document and yields ``[]``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens: list[str] = []
    for raw in pointer[1:].split("/"):
        tokens.append(_unescape(raw, pointer))
    return tokens


def _unescape(token: str, pointer: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch != "~":
            out.append(ch)
            i += 1
            continue
        nxt = token[i + 1] if i + 1 < len(token) else ""
        if nxt == "0":
            out.append("~")
        elif nxt == "1":
            out.append("/")
        else:
            raise JsonPatchError(f"invalid escape '~{nxt}' in pointer {pointer!r}")
        i += 2
    return "".join(out)


def _parse_index(token: str, container: list[Any], pointer: str, *, allow_end: bool) -> int:
    if allow_end and token == "-":
        return len(container)
    if not _INDEX_RE.match(token):
        raise JsonPatchError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of bounds in pointer {pointer!r}")
    return index


def _lookup_parent(document: Any, tokens: list[str], pointer: str) -> Any:
    """Return the container addressed by all but the last token."""
    node = document
    for token in tokens[:-1]:
        node = _step(node, token, pointer)
    return node


def _step(node: Any, token: str, pointer: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise JsonPatchError(f"missing member {token!r} in pointer {pointer!r}")
        return node[token]
    if isinstance(node, list):
        index = _parse_index(token, node, pointer, allow_end=False)
        return node[index]
    raise JsonPatchError(f"cannot traverse scalar at {token!r} in pointer {pointer!r}")


def _get(document: Any, pointer: str) -> Any:
    tokens = parse_pointer(pointer)
    node = document
    for token in tokens:
        node = _step(node, token, pointer)
    return node


def _json_equal(a: Any, b: Any) -> bool:
    """Equality that keeps JSON booleans distinct from numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return a == b


def _add(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return copy.deepcopy(value)
    parent = _lookup_parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        index = _parse_index(key, parent, pointer, allow_end=True)
        parent.insert(index, value)
    else:
        raise JsonPatchError(f"parent of {pointer!r} is a scalar")
    return document


def _remove(document: Any, pointer: str) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _lookup_parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"missing member {key!r} in pointer {pointer!r}")
        del parent[key]
    elif isinstance(parent, list):
        index = _parse_index(key, parent, pointer, allow_end=False)
        del parent[index]
    else:
        raise JsonPatchError(f"parent of {pointer!r} is a scalar")
    return document


def _replace(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return copy.deepcopy(value)
    parent = _lookup_parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"missing member {key!r} in pointer {pointer!r}")
        parent[key] = value
    elif isinstance(parent, list):
        index = _parse_index(key, parent, pointer, allow_end=False)
        parent[index] = value
    else:
        raise JsonPatchError(f"parent of {pointer!r} is a scalar")
    return document


def _require_str(op: dict[str, Any], field: str, index: int) -> str:
    if field not in op:
        raise JsonPatchError(f"operation {index} is missing '{field}'")
    if not isinstance(op[field], str):
        raise JsonPatchError(f"operation {index} '{field}' must be a string")
    return op[field]


def _apply_one(document: Any, op: dict[str, Any], index: int) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    name = op.get("op")
    if name not in _OPERATIONS:
        raise JsonPatchError(f"operation {index} has unknown op {name!r}")
    path = _require_str(op, "path", index)

    if name in ("add", "replace", "test"):
        if "value" not in op:
            raise JsonPatchError(f"operation {index} ({name}) is missing 'value'")
        value = copy.deepcopy(op["value"])
    if name in ("move", "copy"):
        source = _require_str(op, "from", index)

    if name == "add":
        return _add(document, path, value)
    if name == "remove":
        return _remove(document, path)
    if name == "replace":
        _get(document, path)  # target must exist
        return _replace(document, path, value)
    if name == "test":
        actual = _get(document, path)
        if not _json_equal(actual, value):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    if name == "copy":
        value = copy.deepcopy(_get(document, source))
        return _add(document, path, value)
    # move
    if path != source and (path.startswith(source + "/")):
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value = _get(document, source)
    if path == source:
        return document
    document = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input is never modified.  If any operation fails, :class:`JsonPatchError`
    is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        working = _apply_one(working, op, index)
    return working
