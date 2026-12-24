"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a sequence of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The caller's document is never mutated: the patch is
applied to a deep copy, so if any operation fails a :class:`JsonPatchError`
is raised and the whole patch is rolled back atomically.

:func:`parse_pointer` splits a JSON Pointer into unescaped reference tokens
(``~1`` becomes ``/`` and ``~0`` becomes ``~``) and :func:`resolve_pointer`
looks a pointer up in a document without modifying it.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_END_OF_ARRAY = "-"
_VALUE_OPS = frozenset({"add", "replace", "test"})
_FROM_OPS = frozenset({"move", "copy"})
_OPS = _VALUE_OPS | _FROM_OPS | {"remove"}


class JsonPointerError(ValueError):
    """Raised for malformed pointers or pointers that do not resolve."""


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or one of its operations fails."""


def parse_pointer(pointer: str) -> list[str]:
    """Split *pointer* into unescaped reference tokens.

    ``""`` refers to the whole document and yields no tokens.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {pointer!r}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must start with '/': {pointer!r}")
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPointerError(f"invalid '~' escape in pointer: {pointer!r}")
    return [
        token.replace("~1", "/").replace("~0", "~")
        for token in pointer[1:].split("/")
    ]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value *pointer* refers to inside *document*."""
    return _get(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply *patch* to a copy of *document* and return the patched copy.

    The operations are applied in order; if any of them fails, a
    :class:`JsonPatchError` is raised and no partial result escapes.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a sequence of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except (JsonPointerError, JsonPatchError) as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from exc
    return result


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError(f"operation must be an object, got {operation!r}")
    op = operation.get("op")
    if op not in _OPS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _required(operation, "path")
    tokens = parse_pointer(path)
    if op in _VALUE_OPS and "value" not in operation:
        raise JsonPatchError(f"{op!r} requires 'value'")

    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        if tokens:
            _remove(document, tokens, path)
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "test":
        actual = _get(document, tokens, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    from_path = _required(operation, "from")
    from_tokens = parse_pointer(from_path)
    if op == "copy":
        value = copy.deepcopy(_get(document, from_tokens, from_path))
        return _add(document, tokens, value, path)
    if from_tokens == tokens:
        _get(document, from_tokens, from_path)
        return document
    if tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(
            f"cannot move {from_path!r} into its own descendant {path!r}"
        )
    value = _remove(document, from_tokens, from_path)
    return _add(document, tokens, value, path)


def _required(operation: Mapping[str, Any], member: str) -> str:
    value = operation.get(member)
    if not isinstance(value, str):
        raise JsonPatchError(f"{operation.get('op')!r} requires string {member!r}")
    return value


def _get(document: Any, tokens: list[str], pointer: str) -> Any:
    value = document
    for token in tokens:
        value = _child(value, token, pointer)
    return value


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = _get(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return parent


def _child(value: Any, token: str, pointer: str) -> Any:
    if isinstance(value, dict):
        if token not in value:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        return value[token]
    if isinstance(value, list):
        return value[_array_index(value, token, pointer, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into scalar at {pointer!r}")


def _array_index(array: list, token: str, pointer: str, *, allow_end: bool) -> int:
    if token == _END_OF_ARRAY and allow_end:
        return len(array)
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    upper = len(array) if allow_end else len(array) - 1
    if index > upper:
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    """Remove the target of *pointer* from *document* and return it."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        return parent.pop(token)
    return parent.pop(_array_index(parent, token, pointer, allow_end=False))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's ``True == 1`` conflation."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
