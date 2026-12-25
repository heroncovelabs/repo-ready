"""Apply RFC 6902 JSON Patch documents with atomic, all-or-nothing semantics.

Pointers follow RFC 6901: ``""`` addresses the whole document, every other
pointer starts with ``/`` and each reference token is unescaped by turning
``~1`` into ``/`` and then ``~0`` into ``~``.  Any other use of ``~`` is
rejected.  Array tokens must be ``0`` or a decimal number without leading
zeros; ``-`` (the element past the end) is accepted only as the target of
``add``.

:func:`apply_patch` works on a deep copy of the document, so the caller's
input is never mutated.  Operations are applied in order to that copy and the
result is returned only when every operation succeeds; the first failure
raises :class:`JsonPatchError` and the partially patched copy is discarded,
which rolls the whole patch back.

``test`` compares values with JSON semantics: ``true`` is not ``1`` and
object member order is irrelevant, while ``1`` and ``1.0`` are equal.

Only the Python standard library is used.
"""

import copy
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a pointer is malformed or a patch cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        stripped = raw.replace("~0", "").replace("~1", "")
        if "~" in stripped:
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    """Return the list index named by ``token``, validated against ``length``."""
    if token == "-" and allow_end:
        return length
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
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
    raise JsonPatchError(f"cannot traverse into a {type(container).__name__} with {token!r}")


def _walk(document: Any, tokens: list[str]) -> Any:
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(token, len(parent), allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add {token!r} to a {type(parent).__name__}")
    return document


def _remove(document: Any, tokens: list[str]) -> tuple[Any, Any]:
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found")
        return document, parent.pop(token)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(token, len(parent), allow_end=False))
    raise JsonPatchError(f"cannot remove {token!r} from a {type(parent).__name__}")


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown operation {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} operation is missing {member!r}")

    path = parse_pointer(operation["path"])
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        value = copy.deepcopy(operation["value"])
        if not path:
            return value
        document, _ = _remove(document, path)
        return _add(document, path, value)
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
    if path == source:
        _walk(document, source)
        return document
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list[Any]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    Either every operation succeeds or :class:`JsonPatchError` is raised and
    no result is produced; ``document`` itself is never modified.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return result
