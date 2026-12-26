"""Apply RFC 6902 JSON Patch documents addressed by RFC 6901 JSON Pointers.

:func:`apply_patch` applies every operation of a patch (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a deep copy of the target
document and returns the patched copy.  The caller's document and patch are
never mutated.  Application is atomic: if any operation fails, a
:class:`JsonPatchError` is raised and no partial result escapes, so the
caller still holds the untouched original.

Pointers are validated strictly:

* a non-empty pointer must start with ``/``;
* ``~`` must be followed by ``0`` (``~``) or ``1`` (``/``);
* array indices must be ``0`` or a decimal without leading zeros, inside the
  array bounds; ``-`` (one past the end) is accepted only as an ``add``
  target;
* every parent named by a pointer must already exist.

``move`` rejects a ``from`` location that is a proper prefix of ``path``,
since an object cannot be moved into one of its own children.  ``test``
compares values by JSON semantics, so ``true`` differs from ``1`` while
``1`` equals ``1.0``.

Only the Python standard library is used.
"""

import copy
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or one of its operations fails."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or cannot be resolved."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    The empty string addresses the whole document and yields ``[]``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must start with '/'")
    return [_unescape(token, pointer) for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` inside ``document`` without changing it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` if the patch is malformed or any operation
    fails; in that case nothing is returned and ``document`` is unchanged.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result


def _unescape(token: str, pointer: str) -> str:
    position = token.find("~")
    while position != -1:
        if token[position + 1 : position + 2] not in ("0", "1"):
            raise JsonPointerError(f"pointer {pointer!r} has an invalid '~' escape")
        position = token.find("~", position + 2)
    return token.replace("~1", "/").replace("~0", "~")


def _list_index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPointerError(f"pointer {pointer!r}: '-' is only valid as an add target")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"pointer {pointer!r}: invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"pointer {pointer!r}: array index {index} out of range")
    return index


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"pointer {pointer!r}: member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_list_index(container, token, pointer, allow_end=False)]
    raise JsonPointerError(f"pointer {pointer!r}: cannot traverse into a scalar")


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"pointer {pointer!r}: parent is not a container")
    return parent


def _add(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_list_index(parent, tokens[-1], pointer, allow_end=True), value)
    return document


def _remove(document: Any, pointer: str) -> tuple[Any, Any]:
    """Remove the value at ``pointer``; return the document and removed value."""
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPointerError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPointerError(f"pointer {pointer!r}: member {tokens[-1]!r} not found")
        return document, parent.pop(tokens[-1])
    return document, parent.pop(_list_index(parent, tokens[-1], pointer, allow_end=False))


def _json_equal(left: Any, right: Any) -> bool:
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


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown operation {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} operation is missing {member!r}")
    path = operation["path"]

    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        resolve_pointer(document, path)
        if path == "":
            return copy.deepcopy(operation["value"])
        document = _remove(document, path)[0]
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(resolve_pointer(document, path), operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = operation["from"]
    if op == "copy":
        return _add(document, path, copy.deepcopy(resolve_pointer(document, source)))
    from_tokens = parse_pointer(source)
    path_tokens = parse_pointer(path)
    if from_tokens == path_tokens:
        resolve_pointer(document, source)
        return document
    if path_tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    document, value = _remove(document, source)
    return _add(document, path, value)
