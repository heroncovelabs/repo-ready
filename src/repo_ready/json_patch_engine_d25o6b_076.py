"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document made of
dicts, lists and scalars.  The caller's document is never mutated: the patch
runs against a deep copy, and the copy is only returned once every operation
has succeeded.  If any operation fails, the working copy is discarded and a
:class:`JsonPatchError` is raised, so the patch is applied atomically.

Pointers are validated strictly:

* a non-empty pointer must start with ``/``;
* ``~`` must be followed by ``0`` (``~``) or ``1`` (``/``);
* array indices must be ``0`` or a decimal without leading zeros, and must
  be in range; ``-`` (one past the end) is only accepted by ``add``;
* the parent of the target location must already exist;
* ``move`` cannot move a location into one of its own descendants.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must start with '/'")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE_RE.search(token):
            raise JsonPointerError(f"invalid escape sequence in pointer {pointer!r}")
    # Order matters: '~01' must decode to '~1', not '/'.
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def _array_index(token: str, array: list, *, allow_end: bool) -> int:
    if allow_end and token == "-":
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into scalar with token {token!r}")


def _walk(document: Any, tokens: list[str]) -> Any:
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` within ``document`` without copying it."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, treating booleans and numbers as distinct types."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(key, parent, allow_end=True), value)
    else:
        raise JsonPointerError(f"cannot add member {key!r} to a scalar")
    return document


def _remove(document: Any, tokens: list[str]) -> tuple[Any, Any]:
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found")
        return document, parent.pop(key)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(key, parent, allow_end=False))
    raise JsonPointerError(f"cannot remove member {key!r} from a scalar")


def _require(operation: dict, name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation {operation.get('op')!r} requires {name!r}")
    return operation[name]


def _apply_operation(document: Any, operation: dict) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("each operation must be an object")
    op = _require(operation, "op")
    path = parse_pointer(_require(operation, "path"))

    if op == "add":
        return _add(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        value = copy.deepcopy(_require(operation, "value"))
        _walk(document, path)  # target must exist
        if not path:
            return value
        document, _ = _remove(document, path)
        return _add(document, path, value)
    if op == "move":
        source = parse_pointer(_require(operation, "from"))
        if source == path:
            _walk(document, source)
            return document
        if path[: len(source)] == source:
            raise JsonPatchError("cannot move a location into one of its descendants")
        document, value = _remove(document, source)
        return _add(document, path, value)
    if op == "copy":
        source = parse_pointer(_require(operation, "from"))
        value = copy.deepcopy(_walk(document, source))
        return _add(document, path, value)
    if op == "test":
        expected = _require(operation, "value")
        if not _json_equal(_walk(document, path), expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    raise JsonPatchError(f"unknown operation {op!r}")


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    The input document and patch are never mutated.  If any operation fails,
    no partial result is returned: the working copy is discarded and
    :class:`JsonPatchError` (or :class:`JsonPointerError`) is raised.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {position}: {exc}") from exc
    return working
