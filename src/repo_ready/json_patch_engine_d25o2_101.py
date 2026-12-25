"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a sequence of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) and returns the patched
document.  Patches are atomic: every operation runs against a private deep
copy, so if any operation fails a :class:`JsonPatchError` is raised and the
caller's document is left exactly as it was.  The caller's input is never
mutated, even on success, and values taken from the patch are copied so the
result never aliases the patch.

JSON Pointers are parsed by :func:`parse_pointer`: ``""`` addresses the whole
document, every other pointer must start with ``/``, and reference tokens are
unescaped with ``~1`` -> ``/`` then ``~0`` -> ``~``.  Any other ``~`` sequence
is rejected.  Array indices must be ``0`` or a decimal without leading zeros;
``-`` (the position past the last element) is accepted only as the target of
``add``.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any, List, Mapping, Sequence, Tuple

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} contains an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` inside ``document`` without mutating it."""
    return _get(document, parse_pointer(pointer))


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    Raises :class:`JsonPatchError` if any operation is malformed or fails; in
    that case no change is visible to the caller.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position}: {exc}") from None
    return working


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    path = parse_pointer(_require(operation, "path"))

    if op == "add":
        return _add(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "remove":
        if not path:
            raise JsonPatchError("cannot remove the document root")
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "move":
        source = parse_pointer(_require(operation, "from"))
        if source == path:
            _get(document, source)
            return document
        if path[: len(source)] == source:
            raise JsonPatchError("cannot move a location into one of its own children")
        return _add(document, path, _remove(document, source))
    if op == "copy":
        source = parse_pointer(_require(operation, "from"))
        return _add(document, path, copy.deepcopy(_get(document, source)))
    if op == "test":
        expected = _require(operation, "value")
        if not _json_equal(_get(document, path), expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    raise JsonPatchError(f"unknown op {op!r}")


def _require(operation: Mapping[str, Any], member: str) -> Any:
    if member not in operation:
        raise JsonPatchError(f"missing required member {member!r}")
    value = operation[member]
    if member in ("path", "from") and not isinstance(value, str):
        raise JsonPatchError(f"member {member!r} must be a string")
    return value


def _get(document: Any, tokens: List[str]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"key {token!r} not found")
            current = current[token]
        elif isinstance(current, list):
            current = current[_index(current, token, allow_end=False)]
        else:
            raise JsonPatchError(f"cannot traverse into {type(current).__name__} with {token!r}")
    return current


def _parent(document: Any, tokens: List[str]) -> Tuple[Any, str]:
    try:
        parent = _get(document, tokens[:-1])
    except JsonPatchError as exc:
        raise JsonPatchError(f"missing parent: {exc}") from None
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent is a {type(parent).__name__}, not a container")
    return parent, tokens[-1]


def _index(array: list, token: str, *, allow_end: bool) -> int:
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


def _add(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, token = _parent(document, tokens)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_index(parent, token, allow_end=True), value)
    return document


def _remove(document: Any, tokens: List[str]) -> Any:
    parent, token = _parent(document, tokens)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"key {token!r} not found")
        return parent.pop(token)
    return parent.pop(_index(parent, token, allow_end=False))


def _replace(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, token = _parent(document, tokens)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"key {token!r} not found")
        parent[token] = value
    else:
        parent[_index(parent, token, allow_end=False)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
