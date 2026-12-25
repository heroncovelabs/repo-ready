"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON-compatible document
built from dicts, lists, strings, numbers, booleans and ``None``.

The caller's document is never mutated: the patch is applied to a deep copy
that is returned only when every operation succeeds.  If any operation fails,
:class:`JsonPatchError` is raised and the partially patched copy is discarded,
so a patch is applied atomically or not at all.

JSON Pointers are parsed by :func:`parse_pointer`: the empty string addresses
the whole document, every other pointer starts with ``/`` and its reference
tokens are unescaped (``~1`` to ``/``, then ``~0`` to ``~``).  A ``~`` that is
not followed by ``0`` or ``1`` is rejected.  Array indices must be ``0`` or a
decimal number without leading zeros; ``-`` (one past the last element) is
only accepted as the target of ``add``.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} contains an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` addresses in ``document`` without copying it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return a patched deep copy of ``document``; raise on any failure.

    The input document and patch are left unchanged whether or not the patch
    succeeds.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position}: {exc}") from None
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if not isinstance(op, str) or op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} requires a {member!r} member")
        if member in ("path", "from"):
            parse_pointer(operation[member])
    path = operation["path"]

    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        if path == "":
            return copy.deepcopy(operation["value"])
        document, _ = _remove(document, path)
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = operation["from"]
    if op == "copy":
        return _add(document, path, copy.deepcopy(resolve_pointer(document, source)))
    # move
    if path == source:
        resolve_pointer(document, source)
        return document
    if path.startswith(source + "/"):
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    document, value = _remove(document, source)
    return _add(document, path, value)


def _add(document: Any, path: str, value: Any) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        return value
    parent = resolve_pointer(document, _join(tokens[:-1]))
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        index = len(parent) if key == "-" else _array_index(key, len(parent) + 1, path)
        parent.insert(index, value)
    else:
        raise JsonPatchError(f"parent of {path!r} is not an object or array")
    return document


def _remove(document: Any, path: str) -> tuple[Any, Any]:
    """Remove the value at ``path`` and return ``(document, removed_value)``."""
    tokens = parse_pointer(path)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = resolve_pointer(document, _join(tokens[:-1]))
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} not found at {path!r}")
        return document, parent.pop(key)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(key, len(parent), path))
    raise JsonPatchError(f"parent of {path!r} is not an object or array")


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found at {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), pointer)]
    raise JsonPatchError(f"cannot traverse into a scalar at {pointer!r}")


def _array_index(token: str, limit: int, pointer: str) -> int:
    """Return ``token`` as an index that must be below ``limit``."""
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    if index >= limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _join(tokens: list[str]) -> str:
    return "".join("/" + token.replace("~", "~0").replace("/", "~1") for token in tokens)


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right
