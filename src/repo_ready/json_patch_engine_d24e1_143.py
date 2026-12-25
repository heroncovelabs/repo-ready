"""Apply RFC 6902 JSON Patch documents atomically.

:func:`apply_patch` runs the ``add``, ``remove``, ``replace``, ``move``,
``copy`` and ``test`` operations against a private copy of the document and
returns the patched copy.  If any operation fails, :class:`JsonPatchError` is
raised and the copy is discarded, so a partially patched document is never
visible.  Neither the document nor the patch is ever mutated, and the result
shares no containers with them.

Locations are RFC 6901 JSON Pointers, parsed by :func:`parse_pointer` and
looked up by :func:`resolve_pointer`.  Array indices must be ``0`` or ASCII
digits without a leading zero; ``-`` (the position after the last element) is
only accepted as the final token of an ``add``, ``move`` or ``copy`` target.

The document root can be added to, replaced, copied and tested, but not
removed, because no JSON document would remain.
"""

from __future__ import annotations

import re

__all__ = [
    "JsonPatchError",
    "JsonPatchTestError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_INVALID_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied.

    ``operation_index`` is the zero-based position of the failing operation,
    or ``None`` when the error is not tied to one.
    """

    def __init__(self, message: str, operation_index: int | None = None) -> None:
        self.operation_index = operation_index
        super().__init__(message)


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


class JsonPatchTestError(JsonPatchError):
    """Raised when a ``test`` operation finds a different value."""


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Return the unescaped reference tokens of an RFC 6901 ``pointer``.

    The empty string addresses the whole document and has no tokens.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(
            f"JSON Pointer must be a string, got {type(pointer).__name__}"
        )
    if not pointer:
        return ()
    if not pointer.startswith("/"):
        raise JsonPointerError(f"JSON Pointer must be empty or start with '/': {pointer!r}")
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPointerError(f"invalid '~' escape in JSON Pointer: {pointer!r}")
    # "~1" must be decoded before "~0" so that "~01" becomes "~1", not "/".
    return tuple(
        token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")
    )


def resolve_pointer(document: object, pointer: str) -> object:
    """Return the value that ``pointer`` addresses inside ``document``."""
    return _resolve(document, parse_pointer(pointer))


def apply_patch(document: object, patch: list[dict]) -> object:
    """Return a copy of ``document`` with every operation of ``patch`` applied.

    Operations run in order.  The first failure raises :class:`JsonPatchError`
    (or a subclass) carrying ``operation_index``, and no change is kept.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = _clone(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}", index) from exc
    return result


def _apply_operation(document: object, operation: object) -> object:
    """Apply one operation to the working copy and return the new root."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"must be an object, got {type(operation).__name__}")
    name = _member(operation, "op")
    if not isinstance(name, str) or name not in _HANDLERS:
        raise JsonPatchError(f"unknown op {name!r}")
    path = parse_pointer(_member(operation, "path"))
    return _HANDLERS[name](document, path, operation)


def _op_add(document: object, path: tuple[str, ...], operation: dict) -> object:
    return _add(document, path, _clone(_member(operation, "value")))


def _op_remove(document: object, path: tuple[str, ...], operation: dict) -> object:
    _remove(document, path)
    return document


def _op_replace(document: object, path: tuple[str, ...], operation: dict) -> object:
    value = _clone(_member(operation, "value"))
    if not path:
        return value
    parent = _resolve(document, path[:-1])
    parent[_existing_key(parent, path[-1])] = value
    return document


def _op_move(document: object, path: tuple[str, ...], operation: dict) -> object:
    source = parse_pointer(_member(operation, "from"))
    if len(source) < len(path) and path[: len(source)] == source:
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    if source == path:
        _resolve(document, source)
        return document
    return _add(document, path, _remove(document, source))


def _op_copy(document: object, path: tuple[str, ...], operation: dict) -> object:
    source = parse_pointer(_member(operation, "from"))
    return _add(document, path, _clone(_resolve(document, source)))


def _op_test(document: object, path: tuple[str, ...], operation: dict) -> object:
    expected = _member(operation, "value")
    if not _json_equal(_resolve(document, path), expected):
        raise JsonPatchTestError(f"test failed: value at {operation['path']!r} differs")
    return document


_HANDLERS = {
    "add": _op_add,
    "remove": _op_remove,
    "replace": _op_replace,
    "move": _op_move,
    "copy": _op_copy,
    "test": _op_test,
}


def _member(operation: dict, name: str) -> object:
    if name not in operation:
        raise JsonPatchError(f"missing required member {name!r}")
    return operation[name]


def _add(document: object, path: tuple[str, ...], value: object) -> object:
    """Add ``value`` at ``path`` in place and return the new root."""
    if not path:
        return value
    parent = _resolve(document, path[:-1])
    token = path[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        index = len(parent) if token == "-" else _array_index(token, len(parent))
        parent.insert(index, value)
    else:
        raise _not_a_container(parent, token)
    return document


def _remove(document: object, path: tuple[str, ...]) -> object:
    """Remove the value at ``path`` in place and return it."""
    if not path:
        raise JsonPatchError("cannot remove the document root")
    parent = _resolve(document, path[:-1])
    # Validate first: ``parent.pop`` would be looked up before its argument.
    key = _existing_key(parent, path[-1])
    return parent.pop(key)


def _resolve(document: object, tokens: tuple[str, ...]) -> object:
    current = document
    for token in tokens:
        current = current[_existing_key(current, token)]
    return current


def _existing_key(container: object, token: str) -> str | int:
    """Return the key or index of the existing child that ``token`` names."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"object has no member {token!r}")
        return token
    if isinstance(container, list):
        if token == "-":
            raise JsonPointerError("array index '-' refers to a nonexistent element")
        return _array_index(token, len(container) - 1)
    raise _not_a_container(container, token)


def _array_index(token: str, maximum: int) -> int:
    """Parse ``token`` as an array index no greater than ``maximum``."""
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    # Comparing lengths first keeps int() away from arbitrarily long digits.
    if len(token) > len(str(maximum)) or int(token) > maximum:
        raise JsonPointerError(f"array index {token} is out of range")
    return int(token)


def _not_a_container(value: object, token: str) -> JsonPointerError:
    return JsonPointerError(
        f"cannot look up {token!r} in a {type(value).__name__}, expected an object or array"
    )


def _clone(value: object) -> object:
    """Copy nested dicts and lists.

    Unlike :func:`copy.deepcopy`, a container referenced from two places
    becomes two copies, so patching one location cannot alter the other.
    """
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return value


def _json_equal(left: object, right: object) -> bool:
    """Compare as JSON: ``1`` equals ``1.0``, but ``true`` is not ``1``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(item, right[key]) for key, item in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return left == right
