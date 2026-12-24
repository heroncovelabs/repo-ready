"""Apply RFC 6902 JSON Patch documents with atomic rollback.

Pointers follow RFC 6901: a pointer is either ``""`` (the whole document) or
a sequence of ``/``-prefixed reference tokens in which ``~1`` stands for ``/``
and ``~0`` for ``~``.  Any other ``~`` escape is rejected.

Array tokens must be ``0`` or a decimal number without leading zeros; the
token ``-`` (one past the last element) is accepted only as the target of
``add``.  Missing parents, out-of-range indices and moving a location into
one of its own descendants raise :class:`JsonPatchError`.

:func:`apply_patch` never mutates the caller's document: operations run on a
deep copy, and the copy is discarded if any operation fails, so a patch is
applied either completely or not at all.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any, Dict, List, Sequence, Tuple

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} contains an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def _array_index(token: str, array: list, *, allow_end: bool) -> int:
    """Return the list index named by ``token``, validating its range."""
    if allow_end and token == "-":
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _child(container: Any, token: str) -> Any:
    """Return the member of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, allow_end=False)]
    raise JsonPatchError(f"cannot reference {token!r} inside a scalar value")


def _resolve(document: Any, tokens: Sequence[str]) -> Any:
    target = document
    for token in tokens:
        target = _child(target, token)
    return target


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    return _resolve(document, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, treating booleans and numbers as distinct types."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _add(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(token, parent, allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add {token!r} to a scalar value")
    return document


def _remove(document: Any, tokens: List[str]) -> Tuple[Any, Any]:
    """Remove the value at ``tokens``; return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _resolve(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found")
        return document, parent.pop(token)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(token, parent, allow_end=False))
    raise JsonPatchError(f"cannot remove {token!r} from a scalar value")


def _field(operation: Dict[str, Any], name: str) -> Any:
    value = operation.get(name, _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"{operation.get('op')!r} operation requires {name!r}")
    return value


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("each patch operation must be an object")
    op = _field(operation, "op")
    path = parse_pointer(_field(operation, "path"))

    if op == "add":
        return _add(document, path, copy.deepcopy(_field(operation, "value")))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        value = copy.deepcopy(_field(operation, "value"))
        _resolve(document, path)
        if not path:
            return value
        document, _ = _remove(document, path)
        return _add(document, path, value)
    if op == "move":
        source = parse_pointer(_field(operation, "from"))
        if source == path:
            _resolve(document, source)
            return document
        if path[: len(source)] == source:
            raise JsonPatchError("cannot move a value into one of its own descendants")
        document, value = _remove(document, source)
        return _add(document, path, value)
    if op == "copy":
        source = parse_pointer(_field(operation, "from"))
        return _add(document, path, copy.deepcopy(_resolve(document, source)))
    if op == "test":
        if not _json_equal(_resolve(document, path), _field(operation, "value")):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    raise JsonPatchError(f"unknown operation {op!r}")


def apply_patch(document: Any, patch: Sequence[Dict[str, Any]]) -> Any:
    """Return a patched copy of ``document``; the input is never mutated.

    If any operation fails, :class:`JsonPatchError` is raised and no partial
    result escapes: all changes made by earlier operations are rolled back.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as error:
            raise JsonPatchError(f"operation {position}: {error}") from None
    return working
