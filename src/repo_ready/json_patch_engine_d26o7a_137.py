"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

``apply_patch(document, patch)`` returns a new document with the operations
applied in order.  The caller's ``document`` and ``patch`` are never mutated:
all work happens on a deep copy, so any failure (bad pointer, failed ``test``
operation, missing parent, invalid index, ...) raises ``PatchError`` and leaves
nothing behind.  That gives atomic rollback without partial results.

Supported operations: ``add``, ``remove``, ``replace``, ``move``, ``copy`` and
``test``.  Pointers are validated strictly: they must be empty or start with
``/``, only ``~0`` and ``~1`` may follow a ``~``, and array indices must be
canonical non-negative decimals (no sign, no leading zeros) within range.
"""

from __future__ import annotations

import copy
from typing import Any

__all__ = [
    "PatchError",
    "PointerError",
    "parse_pointer",
    "unescape_token",
    "escape_token",
    "resolve_pointer",
    "apply_patch",
]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class PatchError(ValueError):
    """Raised when a patch document is malformed or cannot be applied."""


class PointerError(PatchError):
    """Raised when a JSON Pointer string is syntactically invalid."""


def escape_token(token: str) -> str:
    """Escape a reference token per RFC 6901 (``~`` -> ``~0``, ``/`` -> ``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token per RFC 6901.

    ``~1`` is decoded before ``~0`` so that ``~01`` becomes ``~1`` (not ``/``).
    Any ``~`` not followed by ``0`` or ``1`` is invalid.
    """
    index = 0
    while True:
        index = token.find("~", index)
        if index == -1:
            break
        if index + 1 >= len(token) or token[index + 1] not in "01":
            raise PointerError(f"invalid escape '~' in pointer token {token!r}")
        index += 2
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    The empty string refers to the whole document and yields ``[]``.
    """
    if not isinstance(pointer, str):
        raise PointerError(f"pointer must be a string, not {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _is_index(token: str) -> bool:
    return token.isascii() and token.isdigit() and (token == "0" or token[0] != "0")


def _array_index(token: str, container: list[Any], pointer: str, *, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return len(container)
    if not _is_index(token):
        raise PatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise PatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _get_child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise PatchError(f"member {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, pointer, allow_end=False)]
    raise PatchError(f"cannot traverse scalar value at {pointer!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` refers to inside ``document``."""
    node = document
    for token in parse_pointer(pointer):
        node = _get_child(node, token, pointer)
    return node


def _split_parent(pointer: str) -> tuple[list[str], str]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise PatchError("operation requires a non-root pointer")
    return tokens[:-1], tokens[-1]


def _parent(document: Any, parent_tokens: list[str], pointer: str) -> Any:
    node = document
    for token in parent_tokens:
        node = _get_child(node, token, pointer)
    return node


def _add(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent_tokens, last = _split_parent(pointer)
    parent = _parent(document, parent_tokens, pointer)
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(last, parent, pointer, allow_end=True), value)
    else:
        raise PatchError(f"cannot add into scalar value at {pointer!r}")
    return document


def _remove(document: Any, pointer: str) -> Any:
    parent_tokens, last = _split_parent(pointer)
    parent = _parent(document, parent_tokens, pointer)
    if isinstance(parent, dict):
        if last not in parent:
            raise PatchError(f"member {last!r} not found in {pointer!r}")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_array_index(last, parent, pointer, allow_end=False)]
    else:
        raise PatchError(f"cannot remove from scalar value at {pointer!r}")
    return document


def _replace(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent_tokens, last = _split_parent(pointer)
    parent = _parent(document, parent_tokens, pointer)
    if isinstance(parent, dict):
        if last not in parent:
            raise PatchError(f"member {last!r} not found in {pointer!r}")
        parent[last] = value
    elif isinstance(parent, list):
        parent[_array_index(last, parent, pointer, allow_end=False)] = value
    else:
        raise PatchError(f"cannot replace inside scalar value at {pointer!r}")
    return document


def _json_equal(a: Any, b: Any) -> bool:
    """Equality where JSON types are distinct: ``1 != True`` and ``1 != 1.0`` is allowed."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    return a == b


def _is_descendant_or_self(path: str, ancestor: str) -> bool:
    return path == ancestor or path.startswith(ancestor + "/")


def _require(op: dict[str, Any], index: int, name: str) -> Any:
    if name not in op:
        raise PatchError(f"operation {index} ({op.get('op')!r}) is missing '{name}'")
    return op[name]


def _apply_one(document: Any, index: int, op: Any) -> Any:
    if not isinstance(op, dict):
        raise PatchError(f"operation {index} must be an object")
    kind = op.get("op")
    if kind not in OPERATIONS:
        raise PatchError(f"operation {index} has unsupported op {kind!r}")
    path = _require(op, index, "path")
    if not isinstance(path, str):
        raise PatchError(f"operation {index} 'path' must be a string")

    if kind == "add":
        return _add(document, path, copy.deepcopy(_require(op, index, "value")))
    if kind == "replace":
        return _replace(document, path, copy.deepcopy(_require(op, index, "value")))
    if kind == "remove":
        return _remove(document, path)
    if kind == "test":
        expected = _require(op, index, "value")
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, expected):
            raise PatchError(f"test operation {index} failed at {path!r}")
        return document

    # move / copy
    source = _require(op, index, "from")
    if not isinstance(source, str):
        raise PatchError(f"operation {index} 'from' must be a string")
    if kind == "copy":
        value = copy.deepcopy(resolve_pointer(document, source))
        return _add(document, path, value)
    # move
    if source != path and _is_descendant_or_self(path, source):
        raise PatchError(
            f"operation {index} cannot move {source!r} into its own descendant {path!r}"
        )
    value = resolve_pointer(document, source)
    document = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the resulting document.

    The inputs are not modified.  If any operation fails, ``PatchError`` is
    raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise PatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        working = _apply_one(working, index, op)
    return working
