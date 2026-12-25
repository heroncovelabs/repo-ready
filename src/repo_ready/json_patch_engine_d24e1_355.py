"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The caller's document and patch are never mutated: the
operations run against a deep copy, so a failure in any operation leaves no
partial changes behind (atomic rollback) and raises :class:`JsonPatchError`.

Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to ``/``
and ``~0`` to ``~`` and rejects any other use of ``~``.  Array indices must be
``0`` or a decimal without leading zeros; ``-`` (one past the end) is only
accepted as the target of ``add``, ``move`` and ``copy``.  A ``move`` whose
``from`` location is a proper prefix of its ``path`` is rejected, since a
value cannot be moved into one of its own children.

``test`` compares values with JSON semantics: ``true`` is not equal to ``1``
and ``1`` is equal to ``1.0``.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_VALUE_OPS = {"add", "replace", "test"}
_FROM_OPS = {"move", "copy"}
_OPS = _VALUE_OPS | _FROM_OPS | {"remove"}


class JsonPatchError(ValueError):
    """Raised when a pointer is malformed or a patch operation fails."""


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    if _ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"invalid '~' escape in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` within ``document`` without copying it."""
    return _get(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` if any operation fails; ``document`` is
    left untouched either way.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position}: {exc}") from None
    return result


def _apply_operation(doc: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _OPS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _member(operation, "path")
    tokens = parse_pointer(path)
    if op in _VALUE_OPS:
        value = _member(operation, "value")
    if op in _FROM_OPS:
        from_path = _member(operation, "from")
        from_tokens = parse_pointer(from_path)

    if op == "add":
        return _add(doc, tokens, copy.deepcopy(value), path)
    if op == "remove":
        _remove(doc, tokens, path)
        return doc
    if op == "replace":
        _get(doc, tokens, path)
        if not tokens:
            return copy.deepcopy(value)
        _remove(doc, tokens, path)
        return _add(doc, tokens, copy.deepcopy(value), path)
    if op == "move":
        if from_tokens == tokens:
            _get(doc, from_tokens, from_path)
            return doc
        if from_tokens == tokens[: len(from_tokens)]:
            raise JsonPatchError(f"cannot move {from_path!r} into its own child {path!r}")
        moved = _remove(doc, from_tokens, from_path)
        return _add(doc, tokens, moved, path)
    if op == "copy":
        copied = copy.deepcopy(_get(doc, from_tokens, from_path))
        return _add(doc, tokens, copied, path)
    actual = _get(doc, tokens, path)
    if not _json_equal(actual, value):
        raise JsonPatchError(f"test failed at {path!r}")
    return doc


def _member(operation: dict[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"{operation['op']!r} operation requires {name!r}")
    return operation[name]


def _list_index(container: list[Any], token: str, pointer: str, *, insert: bool) -> int:
    if insert and token == "-":
        return len(container)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(container) if insert else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_list_index(container, token, pointer, insert=False)]
    raise JsonPatchError(f"cannot traverse into a scalar at {pointer!r}")


def _get(doc: Any, tokens: list[str], pointer: str) -> Any:
    for token in tokens:
        doc = _child(doc, token, pointer)
    return doc


def _parent(doc: Any, tokens: list[str], pointer: str) -> Any:
    parent = _get(doc, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return parent


def _add(doc: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(doc, tokens, pointer)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_list_index(parent, tokens[-1], pointer, insert=True), value)
    return doc


def _remove(doc: Any, tokens: list[str], pointer: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(doc, tokens, pointer)
    if isinstance(parent, dict):
        _child(parent, tokens[-1], pointer)
        return parent.pop(tokens[-1])
    return parent.pop(_list_index(parent, tokens[-1], pointer, insert=False))


def _json_equal(left: Any, right: Any) -> bool:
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
