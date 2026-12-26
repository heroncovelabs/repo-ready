"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The patch is atomic: operations run against a deep copy
of the input, so if any operation fails a :class:`JsonPatchError` is raised
and the caller's document is left exactly as it was.

Pointers are parsed by :func:`parse_pointer`.  A pointer is either ``""``
(the whole document) or a sequence of ``/``-prefixed reference tokens in
which ``~1`` decodes to ``/`` and ``~0`` decodes to ``~``.  Any other use of
``~`` is rejected.  Array indices must be ``0`` or a decimal number without
leading zeros; ``-`` (one past the last element) is accepted only as the
target of ``add``, ``move`` or ``copy``.

The ``test`` operation compares values with JSON semantics: ``true`` is not
equal to ``1`` and object member order is irrelevant.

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
_REQUIRED_MEMBERS = {
    "add": ("value",),
    "remove": (),
    "replace": ("value",),
    "move": ("from",),
    "copy": ("from",),
    "test": ("value",),
}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or an operation cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw):
            raise JsonPointerError(f"pointer {pointer!r} has an invalid '~' escape")
        # Decode ~1 before ~0 so that "~01" becomes "~1" rather than "/".
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references inside ``document``."""
    target = document
    for token in parse_pointer(pointer):
        target = _child(target, token, pointer)
    return target


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return ``document`` with every operation in ``patch`` applied.

    The input is never mutated; on failure no partial result is exposed.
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


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    if not isinstance(operation.get("path"), str):
        raise JsonPatchError(f"{op} requires a string 'path'")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op} requires {member!r}")
    path = operation["path"]

    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = operation["from"]
    if not isinstance(source, str):
        raise JsonPatchError(f"{op} requires a string 'from'")
    if op == "copy":
        return _add(document, path, copy.deepcopy(resolve_pointer(document, source)))
    # move
    from_tokens = parse_pointer(source)
    path_tokens = parse_pointer(path)
    if from_tokens == path_tokens:
        resolve_pointer(document, source)
        return document
    if path_tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    document, value = _remove(document, source)
    return _add(document, path, value)


def _split_parent(document: Any, pointer: str) -> tuple[Any, str]:
    """Return the container holding the last token of ``pointer`` and that token."""
    tokens = parse_pointer(pointer)
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not an object or array")
    return parent, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _split_parent(document, pointer)
    if isinstance(parent, dict):
        parent[token] = value
    elif token == "-":
        parent.append(value)
    else:
        index = _array_index(token, pointer)
        if index > len(parent):
            raise JsonPointerError(f"index {index} out of range in {pointer!r}")
        parent.insert(index, value)
    return document


def _replace(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _split_parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        parent[token] = value
    else:
        index = _array_index(token, pointer)
        if index >= len(parent):
            raise JsonPointerError(f"index {index} out of range in {pointer!r}")
        parent[index] = value
    return document


def _remove(document: Any, pointer: str) -> tuple[Any, Any]:
    """Remove the value at ``pointer``; return the document and the removed value."""
    if pointer == "":
        raise JsonPatchError("cannot remove the document root")
    parent, token = _split_parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        return document, parent.pop(token)
    index = _array_index(token, pointer)
    if index >= len(parent):
        raise JsonPointerError(f"index {index} out of range in {pointer!r}")
    return document, parent.pop(index)


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        index = _array_index(token, pointer)
        if index >= len(container):
            raise JsonPointerError(f"index {index} out of range in {pointer!r}")
        return container[index]
    raise JsonPointerError(f"cannot traverse into scalar at token {token!r} in {pointer!r}")


def _array_index(token: str, pointer: str) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    return int(token)


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right
