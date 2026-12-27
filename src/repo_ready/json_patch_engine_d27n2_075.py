"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` deep-copies the caller's document and applies every
operation (``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test``)
to that copy.  The patch is atomic: if any operation fails, a
:class:`JsonPatchError` is raised, the partially patched copy is discarded and
the caller's document is left exactly as it was.

JSON Pointers are parsed by :func:`parse_pointer`.  A pointer is either the
empty string (the whole document) or a sequence of ``/``-prefixed reference
tokens in which ``~1`` decodes to ``/`` and ``~0`` decodes to ``~``.  Any other
``~`` sequence is rejected.

Array indices must be ``0`` or a decimal number without leading zeros.  The
``-`` token (one past the last element) is accepted only as the target of
``add``.  Operations whose parent container does not exist fail, and ``move``
refuses to relocate a value into one of its own descendants.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of an RFC 6901 JSON Pointer."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE_RE.search(token):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def _array_index(token: str, array: list, *, allow_end: bool) -> int:
    """Resolve ``token`` to an index of ``array``, inclusive of the end if allowed."""
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError("index '-' is only valid as an 'add' target")
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} is out of range")
    return index


def _resolve(document: Any, tokens: list[str]) -> Any:
    """Return the value that ``tokens`` points at inside ``document``."""
    node = document
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchError(f"member {token!r} does not exist")
            node = node[token]
        elif isinstance(node, list):
            node = node[_array_index(token, node, allow_end=False)]
        else:
            raise JsonPatchError(f"cannot traverse into a scalar with token {token!r}")
    return node


def _parent(document: Any, tokens: list[str]) -> Any:
    """Return the existing container that holds the last token of ``tokens``."""
    parent = _resolve(document, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError("parent of the target location is not a container")
    return parent


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_array_index(tokens[-1], parent, allow_end=True), value)
    return document


def _remove(document: Any, tokens: list[str]) -> tuple[Any, Any]:
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _parent(document, tokens)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"member {tokens[-1]!r} does not exist")
        return document, parent.pop(tokens[-1])
    return document, parent.pop(_array_index(tokens[-1], parent, allow_end=False))


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"member {tokens[-1]!r} does not exist")
        parent[tokens[-1]] = value
    else:
        parent[_array_index(tokens[-1], parent, allow_end=False)] = value
    return document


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
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right


def _field(operation: dict, name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation is missing {name!r}")
    return operation[name]


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("each operation must be an object")
    op = _field(operation, "op")
    path = parse_pointer(_field(operation, "path"))
    if op == "add":
        return _add(document, path, copy.deepcopy(_field(operation, "value")))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(_field(operation, "value")))
    if op == "move":
        source = parse_pointer(_field(operation, "from"))
        if len(path) > len(source) and path[: len(source)] == source:
            raise JsonPatchError("cannot move a value into one of its own descendants")
        if source == path:
            _resolve(document, source)
            return document
        document, value = _remove(document, source)
        return _add(document, path, value)
    if op == "copy":
        source = parse_pointer(_field(operation, "from"))
        value = copy.deepcopy(_resolve(document, source))
        return _add(document, path, value)
    if op == "test":
        if not _json_equal(_resolve(document, path), _field(operation, "value")):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    raise JsonPatchError(f"unknown operation {op!r}")


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Return a patched copy of ``document``; the input is never mutated.

    Raises :class:`JsonPatchError` if any operation fails, in which case no
    change from the patch is visible to the caller.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position}: {exc}") from None
    return working
