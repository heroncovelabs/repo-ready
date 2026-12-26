"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document made of
dicts, lists and scalars.  The caller's document is never mutated: the patch
runs against a deep copy, and the patched copy is returned only when every
operation succeeds.  Any failure raises :class:`JsonPatchError` and discards
the partial work, so a patch is applied atomically or not at all.

Pointers follow RFC 6901: ``""`` is the whole document, every other pointer
starts with ``/``, and inside a reference token ``~1`` means ``/`` and ``~0``
means ``~``.  Any other use of ``~`` is rejected.  Array indices must be
``0`` or a decimal number without leading zeros; ``-`` (one past the last
element) is accepted only as the target of ``add``, ``move`` or ``copy``.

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
_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPointerError(ValueError):
    """Raised for malformed pointers or pointers that do not resolve."""


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or one of its operations fails."""


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE_RE.search(token):
            raise JsonPointerError(f"pointer {pointer!r} has an invalid '~' escape")
    # Unescape ~1 before ~0 so that "~01" becomes "~1" rather than "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def _list_index(container: list, token: str, *, allow_end: bool) -> int:
    """Convert ``token`` to an index into ``container``.

    With ``allow_end`` the index may equal ``len(container)`` (or be ``-``),
    which is the insertion point used by ``add``.
    """
    size = len(container)
    if token == "-":
        if allow_end:
            return size
        raise JsonPointerError("index '-' refers to a nonexistent element")
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = size if allow_end else size - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range for length {size}")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_list_index(container, token, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into {type(container).__name__} with {token!r}")


def _walk(document: Any, tokens: list[str]) -> Any:
    value = document
    for token in tokens:
        value = _child(value, token)
    return value


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_list_index(parent, token, allow_end=True), value)
    else:
        raise JsonPointerError(f"parent of {token!r} is not a container")
    return document


def _remove(document: Any, tokens: list[str]) -> tuple[Any, Any]:
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPointerError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found")
        return document, parent.pop(token)
    if isinstance(parent, list):
        return document, parent.pop(_list_index(parent, token, allow_end=False))
    raise JsonPointerError(f"parent of {token!r} is not a container")


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found")
        parent[token] = value
    elif isinstance(parent, list):
        parent[_list_index(parent, token, allow_end=False)] = value
    else:
        raise JsonPointerError(f"parent of {token!r} is not a container")
    return document


def _require(operation: dict, member: str) -> Any:
    if member not in operation:
        raise JsonPatchError(f"missing required member {member!r}")
    return operation[member]


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = _require(operation, "op")
    path = parse_pointer(_require(operation, "path"))

    if op == "add":
        return _add(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "test":
        expected = _require(operation, "value")
        if not _json_equal(_walk(document, path), expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    if op == "move":
        source = parse_pointer(_require(operation, "from"))
        if source == path:
            _walk(document, source)
            return document
        if path[: len(source)] == source:
            raise JsonPatchError("cannot move a value into one of its own descendants")
        document, value = _remove(document, source)
        return _add(document, path, value)
    if op == "copy":
        source = parse_pointer(_require(operation, "from"))
        return _add(document, path, copy.deepcopy(_walk(document, source)))
    raise JsonPatchError(f"unknown operation {op!r}")


def apply_patch(document: Any, patch: list) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    The input document is left untouched.  If any operation fails, a
    :class:`JsonPatchError` naming the failing operation's index is raised
    and none of the patch's changes are visible.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except (JsonPatchError, JsonPointerError) as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from exc
    return result
