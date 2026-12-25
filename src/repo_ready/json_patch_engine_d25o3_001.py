"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a sequence of patch operations (``add``,
``remove``, ``replace``, ``move``, ``copy`` and ``test``) to a JSON document
and returns the patched result.  The caller's document is never mutated: all
operations run against a deep copy, so a patch is atomic.  If any operation
fails, :class:`JsonPatchError` is raised, the partially patched copy is
discarded and the original document is left exactly as it was.

:func:`parse_pointer` validates a JSON Pointer and returns its unescaped
reference tokens (``~1`` becomes ``/`` and ``~0`` becomes ``~``), and
:func:`resolve_pointer` looks a pointer up in a document without modifying it.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Mapping
from typing import Any

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_APPEND = "-"
_VALUE_OPS = frozenset({"add", "replace", "test"})
_FROM_OPS = frozenset({"move", "copy"})


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed pointers or pointers that do not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of ``pointer``.

    ``""`` refers to the whole document and yields no tokens.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _INVALID_ESCAPE.search(token):
            raise JsonPointerError(f"invalid '~' escape in pointer {pointer!r}")
    # ``~1`` must be decoded before ``~0`` so that ``~01`` becomes ``~1``.
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    target = document
    for token in parse_pointer(pointer):
        target = _child(target, token, pointer)
    return target


def apply_patch(document: Any, patch: Iterable[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a deep copy of ``document`` and return the result.

    Either every operation succeeds or :class:`JsonPatchError` is raised and
    no change is visible: ``document`` itself is never modified.
    """
    if isinstance(patch, (str, bytes, Mapping)) or not isinstance(patch, Iterable):
        raise JsonPatchError("patch must be a sequence of operation objects")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    path = _require_string(operation, "path")
    if op in _VALUE_OPS and "value" not in operation:
        raise JsonPatchError(f"'{op}' operation requires 'value'")
    source = _require_string(operation, "from") if op in _FROM_OPS else ""

    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        document, _ = _remove(document, path)
        return document
    if op == "replace":
        if path != "":
            document, _ = _remove(document, path)
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "move":
        from_tokens, path_tokens = parse_pointer(source), parse_pointer(path)
        if from_tokens == path_tokens:
            resolve_pointer(document, source)
            return document
        if from_tokens == path_tokens[: len(from_tokens)]:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        document, value = _remove(document, source)
        return _add(document, path, value)
    if op == "copy":
        return _add(document, path, copy.deepcopy(resolve_pointer(document, source)))
    if op == "test":
        if not _json_equal(resolve_pointer(document, path), operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    raise JsonPatchError(f"unknown operation {op!r}")


def _require_string(operation: Mapping[str, Any], member: str) -> str:
    value = operation.get(member)
    if not isinstance(value, str):
        raise JsonPatchError(f"operation requires a string '{member}'")
    return value


def _split_parent(document: Any, pointer: str) -> tuple[Any, str]:
    """Return the container holding the target of ``pointer`` and its key."""
    tokens = parse_pointer(pointer)
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not an object or array")
    return parent, tokens[-1]


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found for pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into a scalar at {pointer!r}")


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    """Return the index ``token`` names; ``allow_end`` permits ``len(array)``."""
    if token == _APPEND and allow_end:
        return len(array)
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def _add(document: Any, path: str, value: Any) -> Any:
    if path == "":
        return value
    parent, token = _split_parent(document, path)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, path, allow_end=True), value)
    return document


def _remove(document: Any, path: str) -> tuple[Any, Any]:
    """Remove the target of ``path`` and return ``(document, removed_value)``."""
    if path == "":
        raise JsonPatchError("cannot remove the whole document")
    parent, token = _split_parent(document, path)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found for pointer {path!r}")
        return document, parent.pop(token)
    return document, parent.pop(_array_index(parent, token, path, allow_end=False))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
