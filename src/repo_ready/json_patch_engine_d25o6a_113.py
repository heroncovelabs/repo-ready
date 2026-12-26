"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The caller's document is never mutated: operations run
against a deep copy, so if any operation fails a :class:`JsonPatchError` is
raised and none of the earlier operations are visible (atomic rollback).

Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to ``/``
and ``~0`` to ``~`` and rejects any other ``~`` sequence.  Array indices must
be ``0`` or a decimal number without leading zeros; ``-`` (one past the last
element) is only accepted as the target of an ``add``.  Every operation except
adding at the root requires the parent container to exist, and ``move`` may
not relocate a value into one of its own descendants.

Only the Python standard library is used.
"""

import copy
from typing import Any

_REQUIRED_MEMBERS = {
    "add": ("value",),
    "remove": (),
    "replace": ("value",),
    "move": ("from",),
    "copy": ("from",),
    "test": ("value",),
}


class JsonPatchError(ValueError):
    """Raised when a patch or pointer is invalid or an operation fails."""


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
        index = raw.find("~")
        while index != -1:
            if raw[index + 1 : index + 2] not in ("0", "1"):
                raise JsonPatchError(f"invalid escape sequence in pointer {pointer!r}")
            index = raw.find("~", index + 2)
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    target = document
    for token in parse_pointer(pointer):
        target = _child(target, token, pointer)
    return target


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` if any operation is malformed or fails; in
    that case no partial result is returned and ``document`` is unchanged.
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
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in ("path", *_REQUIRED_MEMBERS[op]):
        if member not in operation:
            raise JsonPatchError(f"{op!r} operation is missing {member!r}")
    path = parse_pointer(operation["path"])

    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        actual = _get(document, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(operation["from"])
    if op == "move":
        if source == path:
            _get(document, source)
            return document
        if source == path[: len(source)]:
            raise JsonPatchError("cannot move a value into one of its own descendants")
        value = _remove(document, source)
    else:
        value = copy.deepcopy(_get(document, source))
    return _add(document, path, value)


def _add(document: Any, path: list[str], value: Any) -> Any:
    if not path:
        return value
    parent = _get(document, path[:-1])
    token = path[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        index = len(parent) if token == "-" else _array_index(token, len(parent) + 1)
        parent.insert(index, value)
    else:
        raise JsonPatchError(f"cannot add to a non-container at {_format(path[:-1])!r}")
    return document


def _remove(document: Any, path: list[str]) -> Any:
    if not path:
        raise JsonPatchError("cannot remove the document root")
    parent = _get(document, path[:-1])
    value = _child(parent, path[-1], _format(path))
    if isinstance(parent, dict):
        del parent[path[-1]]
    else:
        del parent[_array_index(path[-1], len(parent))]
    return value


def _replace(document: Any, path: list[str], value: Any) -> Any:
    if not path:
        return value
    parent = _get(document, path[:-1])
    _child(parent, path[-1], _format(path))
    if isinstance(parent, dict):
        parent[path[-1]] = value
    else:
        parent[_array_index(path[-1], len(parent))] = value
    return document


def _get(document: Any, path: list[str]) -> Any:
    target = document
    for depth, token in enumerate(path):
        target = _child(target, token, _format(path[: depth + 1]))
    return target


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container))]
    raise JsonPatchError(f"path {pointer!r} traverses a non-container value")


def _array_index(token: str, limit: int) -> int:
    """Return ``token`` as an index in ``range(limit)`` or raise."""
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    if index >= limit:
        raise JsonPatchError(f"array index {index} is out of range")
    return index


def _format(path: list[str]) -> str:
    return "".join("/" + token.replace("~", "~0").replace("/", "~1") for token in path)


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's ``True == 1`` conflation."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
