"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` works on a deep copy of the caller's document, so the input is
never mutated and any failure in the middle of a patch leaves nothing behind:
the partially patched copy is simply discarded (atomic rollback).

Pointers are validated strictly: ``~`` must be followed by ``0`` or ``1``,
array indices must be ``0`` or a non-zero-led decimal number, and ``-`` is only
accepted as the position past the end of an array in ``add``.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "PointerError",
    "PatchTestError",
    "OPERATIONS",
    "escape_token",
    "unescape_token",
    "parse_pointer",
    "validate_pointer",
    "resolve",
    "json_equal",
    "apply_patch",
]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")


class JsonPatchError(ValueError):
    """Raised for any invalid patch, pointer, or failed operation."""


class PointerError(JsonPatchError):
    """Raised for a malformed JSON Pointer or one that does not resolve."""


class PatchTestError(JsonPatchError):
    """Raised when a ``test`` operation does not match."""


def escape_token(token: str) -> str:
    """Escape a reference token for use inside a JSON Pointer (RFC 6901 §3)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token; ``~1`` becomes ``/`` and ``~0`` becomes ``~``."""
    _check_escapes(token)
    return token.replace("~1", "/").replace("~0", "~")


def _check_escapes(token: str) -> None:
    i = 0
    while True:
        i = token.find("~", i)
        if i < 0:
            return
        if i + 1 >= len(token) or token[i + 1] not in "01":
            raise PointerError(f"invalid '~' escape in pointer token {token!r}")
        i += 2


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of ``pointer``.

    ``""`` denotes the whole document and yields ``[]``. Any other pointer must
    start with ``/``.
    """
    if not isinstance(pointer, str):
        raise PointerError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PointerError(f"JSON Pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def validate_pointer(pointer: str) -> None:
    """Raise ``PointerError`` if ``pointer`` is not a well-formed JSON Pointer."""
    parse_pointer(pointer)


def _index(token: str, container: list[Any]) -> int:
    """Convert a reference token into a valid index for an existing list element."""
    if not _INDEX_RE.match(token):
        raise PointerError(f"invalid array index {token!r}")
    idx = int(token)
    if idx >= len(container):
        raise PointerError(f"array index {idx} out of range (length {len(container)})")
    return idx


def _step(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise PointerError(f"key {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, container)]
    raise PointerError(f"cannot traverse into scalar at {pointer!r}")


def resolve(doc: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` inside ``doc`` without mutating it."""
    node = doc
    for tok in parse_pointer(pointer):
        node = _step(node, tok, pointer)
    return node


def json_equal(a: Any, b: Any) -> bool:
    """JSON value equality: booleans never equal numbers (``True != 1``)."""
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


def _parent_and_key(doc: Any, pointer: str) -> tuple[Any, str]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise PointerError("operation requires a non-root path")
    parent = doc
    for tok in tokens[:-1]:
        parent = _step(parent, tok, pointer)
    return parent, tokens[-1]


def _add(doc: Any, pointer: str, value: Any) -> Any:
    if not parse_pointer(pointer):
        return copy.deepcopy(value)
    parent, key = _parent_and_key(doc, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            if not _INDEX_RE.match(key):
                raise PointerError(f"invalid array index {key!r}")
            idx = int(key)
            if idx > len(parent):
                raise PointerError(f"array index {idx} out of range for add")
            parent.insert(idx, value)
    else:
        raise PointerError(f"parent of {pointer!r} is not a container")
    return doc


def _remove(doc: Any, pointer: str) -> Any:
    if not parse_pointer(pointer):
        raise JsonPatchError("cannot remove the document root")
    parent, key = _parent_and_key(doc, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise PointerError(f"key {key!r} not found for remove")
        del parent[key]
    elif isinstance(parent, list):
        if key == "-":
            raise PointerError("'-' is not a valid index for remove")
        del parent[_index(key, parent)]
    else:
        raise PointerError(f"parent of {pointer!r} is not a container")
    return doc


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    if not parse_pointer(pointer):
        return copy.deepcopy(value)
    parent, key = _parent_and_key(doc, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise PointerError(f"key {key!r} not found for replace")
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            raise PointerError("'-' is not a valid index for replace")
        parent[_index(key, parent)] = value
    else:
        raise PointerError(f"parent of {pointer!r} is not a container")
    return doc


def _get_required(op: dict[str, Any], name: str, index: int) -> Any:
    if name not in op:
        raise JsonPatchError(f"operation {index} is missing required member {name!r}")
    return op[name]


def _pointer_arg(op: dict[str, Any], name: str, index: int) -> str:
    value = _get_required(op, name, index)
    if not isinstance(value, str):
        raise JsonPatchError(f"operation {index} member {name!r} must be a string")
    validate_pointer(value)
    return value


def _apply_one(doc: Any, op: Any, index: int) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    kind = _get_required(op, "op", index)
    if kind not in OPERATIONS:
        raise JsonPatchError(f"operation {index} has unknown op {kind!r}")
    path = _pointer_arg(op, "path", index)

    if kind == "add":
        return _add(doc, path, _get_required(op, "value", index))
    if kind == "remove":
        return _remove(doc, path)
    if kind == "replace":
        return _replace(doc, path, _get_required(op, "value", index))

    if kind == "test":
        expected = _get_required(op, "value", index)
        actual = resolve(doc, path)
        if not json_equal(actual, expected):
            raise PatchTestError(f"test operation {index} failed at {path!r}")
        return doc

    src = _pointer_arg(op, "from", index)
    if kind == "copy":
        return _add(doc, path, copy.deepcopy(resolve(doc, src)))
    if kind == "move":
        src_tokens = parse_pointer(src)
        dst_tokens = parse_pointer(path)
        if len(dst_tokens) > len(src_tokens) and dst_tokens[: len(src_tokens)] == src_tokens:
            raise JsonPatchError(
                f"operation {index} cannot move {src!r} into its own descendant {path!r}"
            )
        value = resolve(doc, src)
        doc = _remove(doc, src)
        return _add(doc, path, value)


def apply_patch(doc: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 ``patch`` to a copy of ``doc`` and return the result.

    The input ``doc`` and ``patch`` are never mutated. If any operation fails,
    ``JsonPatchError`` (or a subclass) is raised and no partial result escapes.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    work = copy.deepcopy(doc)
    for index, op in enumerate(patch):
        work = _apply_one(work, op, index)
    return work
