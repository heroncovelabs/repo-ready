"""Apply RFC 6902 JSON Patch documents addressed by RFC 6901 JSON Pointers.

:func:`apply_patch` runs every operation (``add``, ``remove``, ``replace``,
``move``, ``copy`` and ``test``) against a deep copy of the caller's document.
The patch is atomic: if any operation fails, a :class:`JsonPatchError` is
raised and no partial result escapes, while the caller's document is never
mutated either way.

Pointers are validated strictly: a non-empty pointer must start with ``/``,
``~`` may only appear as ``~0`` (``~``) or ``~1`` (``/``), array indices must
be ``0`` or a decimal number without leading zeros, and ``-`` (the slot past
the last element) is only accepted as the target of ``add``.  Missing parents,
out-of-range indices and moving a location into its own descendant are
rejected.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any, List

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or one of its operations fails."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or cannot be resolved."""


def parse_pointer(pointer: str) -> List[str]:
    """Split ``pointer`` into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for token in pointer[1:].split("/"):
        if re.search(r"~(?![01])", token):
            raise JsonPointerError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(token.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` inside ``document`` without mutating it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: List[dict]) -> Any:
    """Return a patched deep copy of ``document``; the input is left untouched."""
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {position}: {exc}") from None
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = parse_pointer(_member(operation, "path"))

    if op == "add":
        return _add(document, path, copy.deepcopy(_member(operation, "value")))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(_member(operation, "value")))
    if op == "test":
        actual = _get(document, path)
        if not _json_equal(actual, _member(operation, "value")):
            raise JsonPatchError(f"test failed at {_format(path)}")
        return document

    source = parse_pointer(_member(operation, "from"))
    if op == "move":
        if source == path:
            _get(document, source)
            return document
        if path[: len(source)] == source:
            raise JsonPatchError(
                f"cannot move {_format(source)} into its own descendant {_format(path)}"
            )
        value = _get(document, source)
        _remove(document, source)
        return _add(document, path, value)
    return _add(document, path, copy.deepcopy(_get(document, source)))


def _member(operation: dict, name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"{operation.get('op')!r} operation is missing {name!r}")
    return operation[name]


def _child(container: Any, token: str, pointer: Any) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"{_format(pointer)}: member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_index(container, token, pointer, allow_end=False)]
    raise JsonPointerError(f"{_format(pointer)}: cannot traverse into a scalar")


def _index(array: list, token: str, pointer: Any, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"{_format(pointer)}: invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"{_format(pointer)}: array index {index} out of range")
    return index


def _get(document: Any, path: List[str]) -> Any:
    value = document
    for token in path:
        value = _child(value, token, path)
    return value


def _parent(document: Any, path: List[str]) -> Any:
    parent = _get(document, path[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"{_format(path)}: parent is not an object or array")
    return parent


def _add(document: Any, path: List[str], value: Any) -> Any:
    if not path:
        return value
    parent = _parent(document, path)
    if isinstance(parent, dict):
        parent[path[-1]] = value
    else:
        parent.insert(_index(parent, path[-1], path, allow_end=True), value)
    return document


def _replace(document: Any, path: List[str], value: Any) -> Any:
    if not path:
        return value
    parent = _parent(document, path)
    if isinstance(parent, dict):
        if path[-1] not in parent:
            raise JsonPointerError(f"{_format(path)}: member {path[-1]!r} not found")
        parent[path[-1]] = value
    else:
        parent[_index(parent, path[-1], path, allow_end=False)] = value
    return document


def _remove(document: Any, path: List[str]) -> None:
    if not path:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, path)
    if isinstance(parent, dict):
        if path[-1] not in parent:
            raise JsonPointerError(f"{_format(path)}: member {path[-1]!r} not found")
        del parent[path[-1]]
    else:
        del parent[_index(parent, path[-1], path, allow_end=False)]


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _format(pointer: Any) -> str:
    if isinstance(pointer, str):
        return repr(pointer)
    escaped = (token.replace("~", "~0").replace("/", "~1") for token in pointer)
    return repr("".join("/" + token for token in escaped))
