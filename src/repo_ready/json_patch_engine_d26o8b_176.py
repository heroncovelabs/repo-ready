"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document made of
dicts, lists and scalars.  The patch is atomic: operations run against a deep
copy of the input, so if any operation fails a :class:`JsonPatchError` is
raised and nothing is applied.  The caller's document is never mutated.

Pointers are validated strictly: a non-empty pointer must start with ``/``,
``~`` must be followed by ``0`` or ``1``, and array indices must be ``0`` or
a decimal number without leading zeros.  The ``-`` index (one past the end)
is accepted only as the target of ``add``.  Parents must already exist, and
``move`` refuses to move a location into one of its own descendants.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_REQUIRED_MEMBERS = {
    "add": ("value",),
    "remove": (),
    "replace": ("value",),
    "move": ("from",),
    "copy": ("from",),
    "test": ("value",),
}


class JsonPatchError(ValueError):
    """Raised when a pointer or patch is invalid or an operation fails."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    # ~1 must be decoded before ~0 so that "~01" becomes "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer.split("/")[1:]]


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    """Convert ``token`` to an index into a list of ``length`` items."""
    if token == "-":
        if allow_end:
            return length
        raise JsonPatchError("array index '-' is only valid for add")
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range for length {length}")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), allow_end=False)]
    raise JsonPatchError(f"cannot traverse into {type(container).__name__} with {token!r}")


def _walk(document: Any, tokens: list[str]) -> Any:
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references in ``document`` (not a copy)."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, treating booleans and numbers as distinct types."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    numeric = (int, float)
    if isinstance(left, numeric) and isinstance(right, numeric):
        return left == right
    return type(left) is type(right) and left == right


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(key, len(parent), allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add {key!r} to {type(parent).__name__}")
    return document


def _remove(document: Any, tokens: list[str]) -> tuple[Any, Any]:
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} not found")
        return document, parent.pop(key)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(key, len(parent), allow_end=False))
    raise JsonPatchError(f"cannot remove {key!r} from {type(parent).__name__}")


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    _child(parent, key)  # The target must already exist.
    if isinstance(parent, list):
        key = _array_index(key, len(parent), allow_end=False)
    parent[key] = value
    return document


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown operation {op!r}")
    if "path" not in operation:
        raise JsonPatchError(f"{op} operation is missing 'path'")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op} operation is missing {member!r}")
    path = parse_pointer(operation["path"])

    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_walk(document, path), operation["value"]):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(operation["from"])
    if op == "copy":
        return _add(document, path, copy.deepcopy(_walk(document, source)))
    if path == source:
        _walk(document, source)  # The source must still exist.
        return document
    if path[: len(source)] == source:
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return a patched copy of ``document``; ``document`` is left unchanged.

    Raises :class:`JsonPatchError` if any operation fails, in which case no
    operation takes effect.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position}: {exc}") from exc
    return working
