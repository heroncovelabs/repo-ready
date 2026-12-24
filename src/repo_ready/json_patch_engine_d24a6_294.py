"""Apply RFC 6902 JSON Patch documents with atomic rollback.

Paths are RFC 6901 JSON Pointers: ``""`` addresses the whole document and
every other pointer is a sequence of ``/``-prefixed reference tokens in which
``~1`` stands for ``/`` and ``~0`` for ``~``.  Any other ``~`` sequence is
rejected.  Array indices must be ``0`` or a decimal number without leading
zeros; the ``-`` token (one past the last element) is accepted only as the
target of ``add`` (and therefore of ``move``/``copy``), where it appends.

:func:`apply_patch` works on a deep copy of the document, so the caller's
input is never mutated.  Operations are applied in order and the patched copy
is returned only if every operation succeeds; on the first failure a
:class:`JsonPatchError` is raised and no partial result escapes, which makes
each patch atomic.

The ``test`` operation compares values with JSON semantics: ``true`` is not
equal to ``1``, while ``1`` and ``1.0`` are equal numbers.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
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
    # ~1 must be decoded before ~0 so that "~01" becomes "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def _array_index(array: list, token: str, *, allow_end: bool) -> int:
    """Return the list index for ``token``; ``allow_end`` permits len/``-``."""
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError("'-' index is only valid as an add target")
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into scalar with token {token!r}")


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
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, key, allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add member {key!r} to a scalar")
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
        return document, parent.pop(_array_index(parent, key, allow_end=False))
    raise JsonPatchError(f"cannot remove member {key!r} from a scalar")


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} not found")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_array_index(parent, key, allow_end=False)] = value
    else:
        raise JsonPatchError(f"cannot replace member {key!r} of a scalar")
    return document


def _field(operation: dict, name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation {operation.get('op')!r} is missing {name!r}")
    return operation[name]


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("each patch operation must be an object")
    op = _field(operation, "op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown operation {op!r}")
    path = parse_pointer(_field(operation, "path"))

    if op == "add":
        return _add(document, path, copy.deepcopy(_field(operation, "value")))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(_field(operation, "value")))
    if op == "test":
        if not _json_equal(_walk(document, path), _field(operation, "value")):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(_field(operation, "from"))
    if op == "copy":
        return _add(document, path, copy.deepcopy(_walk(document, source)))
    # move
    if path == source:
        _walk(document, source)
        return document
    if path[: len(source)] == source:
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` if any operation fails; the caller's
    document is never modified, so a failed patch leaves no partial changes.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return result
