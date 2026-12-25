"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` never mutates the caller's document: every operation runs
against a deep copy, so a failure part-way through a patch leaves the input
exactly as it was (atomic rollback) and no partial result escapes.
"""

from __future__ import annotations

import copy
from typing import Any, Iterable, Mapping

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens (RFC 6901)."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        stripped = raw.replace("~0", "").replace("~1", "")
        if "~" in stripped:
            raise JsonPatchError(f"invalid escape sequence in pointer {pointer!r}")
        # Order matters: "~01" must decode to "~1", not "/".
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(container: list, token: str, *, allow_end: bool) -> int:
    if allow_end and token == "-":
        return len(container)
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range for length {len(container)}")
    return index


def _child(node: Any, token: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise JsonPatchError(f"member {token!r} not found")
        return node[token]
    if isinstance(node, list):
        return node[_array_index(node, token, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into {type(node).__name__} with token {token!r}")


def _walk(doc: Any, tokens: list[str]) -> Any:
    node = doc
    for token in tokens:
        node = _child(node, token)
    return node


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``doc`` without modifying it."""
    return _walk(doc, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(doc, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, token, allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add member to {type(parent).__name__}")
    return doc


def _remove(doc: Any, tokens: list[str]) -> tuple[Any, Any]:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(doc, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found")
        return doc, parent.pop(token)
    if isinstance(parent, list):
        return doc, parent.pop(_array_index(parent, token, allow_end=False))
    raise JsonPatchError(f"cannot remove member from {type(parent).__name__}")


def _require(operation: Mapping[str, Any], field: str) -> Any:
    if field not in operation:
        raise JsonPatchError(f"missing required field {field!r}")
    return operation[field]


def _apply_operation(doc: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = _require(operation, "op")
    if op not in OPERATIONS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = parse_pointer(_require(operation, "path"))

    if op == "add":
        return _add(doc, path, copy.deepcopy(_require(operation, "value")))
    if op == "remove":
        return _remove(doc, path)[0]
    if op == "replace":
        value = copy.deepcopy(_require(operation, "value"))
        _walk(doc, path)  # target must already exist
        if not path:
            return value
        doc, _ = _remove(doc, path)
        return _add(doc, path, value)
    if op == "test":
        if not _json_equal(_walk(doc, path), _require(operation, "value")):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return doc

    source = parse_pointer(_require(operation, "from"))
    if op == "copy":
        return _add(doc, path, copy.deepcopy(_walk(doc, source)))
    # move
    if source == path:
        _walk(doc, source)
        return doc
    if path[: len(source)] == source:
        raise JsonPatchError("cannot move a location into its own descendant")
    doc, value = _remove(doc, source)
    return _add(doc, path, value)


def apply_patch(doc: Any, patch: Iterable[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``doc`` and return the patched document.

    The input is never mutated. If any operation fails, a ``JsonPatchError``
    is raised and none of the earlier operations take effect.
    """
    if isinstance(patch, (str, bytes, Mapping)):
        raise JsonPatchError("patch must be a sequence of operations")
    result = copy.deepcopy(doc)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return result
