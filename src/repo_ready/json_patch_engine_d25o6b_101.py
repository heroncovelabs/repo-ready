"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

``apply_patch`` never mutates its inputs. Operations are applied to a deep
copy of the document; if any operation fails, the copy is discarded and a
``JsonPatchError`` is raised, so the caller's document is left untouched
(atomic rollback). On success the patched copy is returned.
"""

from __future__ import annotations

import copy
from typing import Any

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

__all__ = [
    "OPERATIONS",
    "JsonPatchError",
    "PatchTestFailed",
    "apply_patch",
    "escape_token",
    "parse_pointer",
    "unescape_token",
    "resolve_pointer",
]


class JsonPatchError(Exception):
    """Raised for any invalid pointer, invalid patch, or failed operation."""


class PatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match the target value."""


# --------------------------------------------------------------------------
# RFC 6901 JSON Pointer
# --------------------------------------------------------------------------

def escape_token(token: str) -> str:
    """Escape a reference token: ``~`` -> ``~0`` then ``/`` -> ``~1``."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token: ``~1`` -> ``/`` then ``~0`` -> ``~``.

    Raises ``JsonPatchError`` for any ``~`` not followed by ``0`` or ``1``.
    """
    out = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            nxt = token[i + 1] if i + 1 < len(token) else ""
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise JsonPatchError(f"invalid escape '~{nxt}' in pointer token {token!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` denotes the whole document and yields ``[]``. Any non-empty pointer
    must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(part) for part in pointer[1:].split("/")]


def _is_index(token: str) -> bool:
    """True for canonical array indices: ``0`` or digits without leading zeros."""
    if not token.isdigit() or not token.isascii():
        return False
    return token == "0" or token[0] != "0"


def _list_index(container: list[Any], token: str, *, allow_end: bool = False) -> int:
    if token == "-" and allow_end:
        return len(container)
    if not _is_index(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range (length {len(container)})")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_list_index(container, token)]
    raise JsonPatchError(f"cannot descend into scalar with token {token!r}")


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` within ``doc`` (no copy is made)."""
    node = doc
    for token in parse_pointer(pointer):
        node = _child(node, token)
    return node


# --------------------------------------------------------------------------
# Patch application
# --------------------------------------------------------------------------

def _split_parent(doc: Any, pointer: str) -> tuple[Any, str]:
    """Return ``(parent_container, last_token)`` for a non-root pointer."""
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("operation requires a non-root path")
    parent = doc
    for token in tokens[:-1]:
        parent = _child(parent, token)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} does not exist or is a scalar")
    return parent, tokens[-1]


def _add(doc: Any, pointer: str, value: Any) -> Any:
    if not parse_pointer(pointer):
        return value
    parent, token = _split_parent(doc, pointer)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_list_index(parent, token, allow_end=True), value)
    return doc


def _remove(doc: Any, pointer: str) -> tuple[Any, Any]:
    if not parse_pointer(pointer):
        raise JsonPatchError("cannot remove the document root")
    parent, token = _split_parent(doc, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found")
        return doc, parent.pop(token)
    return doc, parent.pop(_list_index(parent, token))


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    if not parse_pointer(pointer):
        return value
    parent, token = _split_parent(doc, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found")
        parent[token] = value
    else:
        parent[_list_index(parent, token)] = value
    return doc


def _json_equal(a: Any, b: Any) -> bool:
    """Equality with JSON semantics: booleans never equal numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if type(a) is not type(b):
        return False
    return a == b


def _is_proper_prefix(prefix: str, path: str) -> bool:
    """True if pointer ``prefix`` is a strict ancestor of pointer ``path``."""
    p_tokens = parse_pointer(prefix)
    q_tokens = parse_pointer(path)
    return len(p_tokens) < len(q_tokens) and q_tokens[: len(p_tokens)] == p_tokens


def _require(op: dict[str, Any], key: str) -> Any:
    if key not in op:
        raise JsonPatchError(f"operation {op.get('op')!r} requires member {key!r}")
    return op[key]


def _apply_one(doc: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("each patch operation must be an object")
    name = op.get("op")
    if name not in OPERATIONS:
        raise JsonPatchError(f"unknown operation {name!r}")
    path = _require(op, "path")
    if not isinstance(path, str):
        raise JsonPatchError("'path' must be a string")

    if name == "add":
        return _add(doc, path, copy.deepcopy(_require(op, "value")))
    if name == "replace":
        return _replace(doc, path, copy.deepcopy(_require(op, "value")))
    if name == "remove":
        doc, _ = _remove(doc, path)
        return doc
    if name == "test":
        expected = _require(op, "value")
        actual = resolve_pointer(doc, path)
        if not _json_equal(actual, expected):
            raise PatchTestFailed(f"test failed at {path!r}")
        return doc

    # move / copy
    source = _require(op, "from")
    if not isinstance(source, str):
        raise JsonPatchError("'from' must be a string")
    if name == "copy":
        value = copy.deepcopy(resolve_pointer(doc, source))
        return _add(doc, path, value)

    # move
    if _is_proper_prefix(source, path):
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    resolve_pointer(doc, source)  # raises if the source is missing
    doc, value = _remove(doc, source)
    return _add(doc, path, value)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch to ``document`` and return the patched copy.

    The inputs are never mutated. If any operation fails, a
    ``JsonPatchError`` (or subclass) is raised and no partial result escapes.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            working = _apply_one(working, op)
        except PatchTestFailed:
            raise
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return working
