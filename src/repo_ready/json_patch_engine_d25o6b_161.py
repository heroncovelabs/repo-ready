"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of patch operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON-like document built
from dicts, lists and scalars.  The caller's document is never mutated: the
patch runs against a deep copy, and if any operation fails the copy is
discarded and :class:`JsonPatchError` is raised, so a patch either applies
completely or not at all.

:func:`parse_pointer` splits a JSON Pointer into reference tokens, unescaping
``~1`` to ``/`` and ``~0`` to ``~``.  Array indices must be ``0`` or a decimal
number without leading zeros; ``-`` (one past the end) is accepted only as an
``add`` target.
"""

from __future__ import annotations

import copy
import re
from typing import Any

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_APPEND = "-"


class JsonPatchError(ValueError):
    """Raised for malformed pointers or patches and for failed operations."""


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of an RFC 6901 JSON Pointer."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} contains an invalid '~' escape")
    # ~1 must be decoded before ~0 so that "~01" becomes "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer.split("/")[1:]]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    return _get(document, parse_pointer(pointer))


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return a patched copy of ``document``; the input is left untouched.

    Raises :class:`JsonPatchError` naming the failing operation if any
    operation is malformed or cannot be applied, in which case no change
    from the patch is visible.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from exc
    return working


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = operation.get("op")
    path = parse_pointer(_require(operation, "path"))

    if op == "add":
        return _add(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "move":
        source = parse_pointer(_require(operation, "from"))
        if len(source) < len(path) and path[: len(source)] == source:
            raise JsonPatchError(
                f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
            )
        value = _remove(document, source)
        return _add(document, path, value)
    if op == "copy":
        source = parse_pointer(_require(operation, "from"))
        return _add(document, path, copy.deepcopy(_get(document, source)))
    if op == "test":
        expected = _require(operation, "value")
        if not _json_equal(_get(document, path), expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    raise JsonPatchError(f"unknown op {op!r}")


def _require(operation: dict[str, Any], member: str) -> Any:
    if member not in operation:
        raise JsonPatchError(f"{operation.get('op')!r} operation is missing {member!r}")
    return operation[member]


def _parse_index(token: str, length: int, *, allow_append: bool) -> int:
    if allow_append and token == _APPEND:
        return length
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_append else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range for length {length}")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_parse_index(token, len(container), allow_append=False)]
    raise JsonPatchError(f"cannot traverse into {type(container).__name__} with {token!r}")


def _get(document: Any, tokens: list[str]) -> Any:
    value = document
    for token in tokens:
        value = _child(value, token)
    return value


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _get(document, tokens[:-1]), tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_parse_index(key, len(parent), allow_append=True), value)
    else:
        raise JsonPatchError(f"cannot add {key!r} to {type(parent).__name__}")
    return document


def _remove(document: Any, tokens: list[str]) -> Any:
    """Remove and return the value at ``tokens``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent, key = _get(document, tokens[:-1]), tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        return parent.pop(key)
    if isinstance(parent, list):
        return parent.pop(_parse_index(key, len(parent), allow_append=False))
    raise JsonPatchError(f"cannot remove {key!r} from {type(parent).__name__}")


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _get(document, tokens[:-1]), tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_parse_index(key, len(parent), allow_append=False)] = value
    else:
        raise JsonPatchError(f"cannot replace {key!r} in {type(parent).__name__}")
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare with JSON semantics, so ``True`` never equals ``1``."""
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
