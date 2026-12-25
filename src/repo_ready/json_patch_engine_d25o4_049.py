"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document.  The caller's
document is never mutated: operations run against a deep copy, and the copy is
only returned once every operation has succeeded.  If any operation fails, a
:class:`JsonPatchError` is raised and the whole patch is rolled back, so no
partial result is ever observable.

JSON Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to
``/`` and ``~0`` to ``~`` (in that order) and rejects any other ``~`` escape.
Array indices must be ``0`` or a decimal number without leading zeros; ``-``
(the position after the last element) is only accepted as an ``add`` target.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_VALUE_OPS = frozenset({"add", "replace", "test"})
_FROM_OPS = frozenset({"move", "copy"})
_ALL_OPS = _VALUE_OPS | _FROM_OPS | {"remove"}
_BAD_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE.search(raw):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    """Return the list index named by ``token``, validating its range."""
    if token == "-":
        if allow_end:
            return length
        raise JsonPatchError("array index '-' is only valid as an add target")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range for length {length}")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), allow_end=False)]
    raise JsonPatchError(f"cannot traverse into scalar with token {token!r}")


def _walk(document: Any, tokens: list[str]) -> Any:
    target = document
    for token in tokens:
        target = _child(target, token)
    return target


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    return _walk(document, parse_pointer(pointer))


def _parent(document: Any, tokens: list[str]) -> Any:
    parent = _walk(document, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError("parent of target location is not a container")
    return parent


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_array_index(tokens[-1], len(parent), allow_end=True), value)
    return document


def _remove(document: Any, tokens: list[str]) -> tuple[Any, Any]:
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"member {tokens[-1]!r} does not exist")
        return document, parent.pop(tokens[-1])
    return document, parent.pop(_array_index(tokens[-1], len(parent), allow_end=False))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _validate(operation: Any, position: int) -> None:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {position} must be an object")
    op = operation.get("op")
    if op not in _ALL_OPS:
        raise JsonPatchError(f"operation {position} has unknown op {op!r}")
    if "path" not in operation:
        raise JsonPatchError(f"operation {position} ({op}) is missing 'path'")
    if op in _VALUE_OPS and "value" not in operation:
        raise JsonPatchError(f"operation {position} ({op}) is missing 'value'")
    if op in _FROM_OPS and "from" not in operation:
        raise JsonPatchError(f"operation {position} ({op}) is missing 'from'")


def _apply_one(document: Any, operation: dict[str, Any]) -> Any:
    op = operation["op"]
    path = parse_pointer(operation["path"])
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        _walk(document, path)
        if path:
            document, _ = _remove(document, path)
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_walk(document, path), operation["value"]):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    source = parse_pointer(operation["from"])
    if op == "copy":
        return _add(document, path, copy.deepcopy(_walk(document, source)))
    if path[: len(source)] == source and len(path) > len(source):
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list[Any]) -> Any:
    """Return ``document`` with ``patch`` applied, leaving the input untouched.

    The patch is atomic: if any operation fails, :class:`JsonPatchError` is
    raised and none of the operations take effect.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    for position, operation in enumerate(patch):
        _validate(operation, position)
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            working = _apply_one(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position} failed: {exc}") from exc
    return working
