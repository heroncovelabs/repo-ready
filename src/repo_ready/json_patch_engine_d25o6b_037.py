"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` applies a sequence of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The patch is atomic: every operation runs against a deep
copy of the input, so if any operation fails a :class:`JsonPatchError` is
raised and the caller's document is left exactly as it was.

``parse_pointer`` validates a JSON Pointer and unescapes its reference tokens
(``~1`` becomes ``/`` and ``~0`` becomes ``~``); ``resolve_pointer`` follows a
pointer through dicts and lists without mutating anything.  Array indices must
be canonical non-negative integers (no sign, no leading zeros); the ``-``
token is accepted only as the target of ``add``.  Only the standard library is
used.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "JsonPatchError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised for malformed pointers, malformed patches or failed operations."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens.

    The empty string addresses the whole document and yields ``[]``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        _check_escapes(raw, pointer)
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _check_escapes(raw: str, pointer: str) -> None:
    index = raw.find("~")
    while index != -1:
        if raw[index + 1 : index + 2] not in ("0", "1"):
            raise JsonPatchError(f"pointer {pointer!r} contains an invalid '~' escape")
        index = raw.find("~", index + 2)


def _array_index(token: str, length: int, pointer: str, *, allow_end: bool) -> int:
    """Convert ``token`` to a list index, bounded by ``length`` (inclusive if ``allow_end``)."""
    if token == "-":
        if allow_end:
            return length
        raise JsonPatchError(f"pointer {pointer!r}: '-' is only valid as an add target")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"pointer {pointer!r}: invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"pointer {pointer!r}: array index {index} out of range")
    return index


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"pointer {pointer!r}: member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), pointer, allow_end=False)]
    raise JsonPatchError(f"pointer {pointer!r}: cannot traverse into a scalar value")


def _walk(document: Any, tokens: list[str], pointer: str) -> Any:
    for token in tokens:
        document = _child(document, token, pointer)
    return document


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` addresses in ``document`` without mutating it."""
    return _walk(document, parse_pointer(pointer), pointer)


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
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _add(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1], pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(last, len(parent), pointer, allow_end=True), value)
    else:
        raise JsonPatchError(f"pointer {pointer!r}: parent is not a container")
    return document


def _remove(document: Any, pointer: str) -> tuple[Any, Any]:
    """Remove the target of ``pointer``; return ``(document, removed_value)``."""
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1], pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"pointer {pointer!r}: member {last!r} not found")
        return document, parent.pop(last)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(last, len(parent), pointer, allow_end=False))
    raise JsonPatchError(f"pointer {pointer!r}: parent is not a container")


def _replace(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1], pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"pointer {pointer!r}: member {last!r} not found")
        parent[last] = value
    elif isinstance(parent, list):
        parent[_array_index(last, len(parent), pointer, allow_end=False)] = value
    else:
        raise JsonPatchError(f"pointer {pointer!r}: parent is not a container")
    return document


def _require(operation: Mapping[str, Any], key: str, position: int) -> Any:
    if key not in operation:
        raise JsonPatchError(f"operation {position}: missing {key!r}")
    return operation[key]


def _apply_operation(document: Any, operation: Mapping[str, Any], position: int) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError(f"operation {position}: must be an object")
    op = _require(operation, "op", position)
    if op not in OPERATIONS:
        raise JsonPatchError(f"operation {position}: unknown op {op!r}")
    path = _require(operation, "path", position)

    if op == "add":
        value = copy.deepcopy(_require(operation, "value", position))
        return _add(document, path, value)
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        value = copy.deepcopy(_require(operation, "value", position))
        return _replace(document, path, value)
    if op == "test":
        expected = _require(operation, "value", position)
        if not _json_equal(resolve_pointer(document, path), expected):
            raise JsonPatchError(f"operation {position}: test failed at {path!r}")
        return document

    from_path = _require(operation, "from", position)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, from_path))
        return _add(document, path, value)
    from_tokens = parse_pointer(from_path)
    path_tokens = parse_pointer(path)
    if from_tokens == path_tokens:
        resolve_pointer(document, from_path)
        return document
    if path_tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(
            f"operation {position}: cannot move {from_path!r} into its own descendant {path!r}"
        )
    document, value = _remove(document, from_path)
    return _add(document, path, value)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` atomically and return the patched document.

    ``document`` is never mutated; on any failure a :class:`JsonPatchError` is
    raised and no partial result escapes.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        working = _apply_operation(working, operation, position)
    return working
