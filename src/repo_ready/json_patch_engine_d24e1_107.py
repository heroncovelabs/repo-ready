"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document made of
dicts, lists and scalars.  The caller's document is never mutated: the patch
runs against a deep copy that is only returned once every operation has
succeeded.  If any operation fails, the partially patched copy is discarded
and :class:`JsonPatchError` is raised, so a patch applies atomically or not at
all.

Pointers are parsed by :func:`parse_pointer`.  ``~1`` decodes to ``/`` and
``~0`` to ``~`` (in that order, so ``~01`` is the literal ``~1``); any other
``~`` sequence is rejected.  Array indices must be ``0`` or a decimal number
without leading zeros, and ``-`` (past the end) is only accepted as the target
of an ``add``.

``test`` compares values with JSON semantics: numbers compare numerically,
but booleans never equal numbers.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch is invalid or cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def _array_index(token: str, array: list, pointer: str, *, allow_end: bool = False) -> int:
    if allow_end and token == "-":
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, pointer)]
    raise JsonPatchError(f"cannot traverse into a scalar at {pointer!r}")


def _walk(document: Any, tokens: list[str], pointer: str) -> Any:
    for token in tokens:
        document = _child(document, token, pointer)
    return document


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references in ``document`` (not a copy)."""
    return _walk(document, parse_pointer(pointer), pointer)


def _parent(document: Any, tokens: list[str], pointer: str) -> tuple[Any, str]:
    parent = _walk(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not an object or array")
    return parent, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent, token = _parent(document, tokens, pointer)
    if isinstance(parent, list):
        parent.insert(_array_index(token, parent, pointer, allow_end=True), value)
    else:
        parent[token] = value
    return document


def _remove(document: Any, pointer: str) -> tuple[Any, Any]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent, token = _parent(document, tokens, pointer)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(token, parent, pointer))
    if token not in parent:
        raise JsonPatchError(f"member {token!r} not found in {pointer!r}")
    return document, parent.pop(token)


def _replace(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent, token = _parent(document, tokens, pointer)
    if isinstance(parent, list):
        parent[_array_index(token, parent, pointer)] = value
    else:
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found in {pointer!r}")
        parent[token] = value
    return document


def _move(document: Any, from_pointer: str, pointer: str) -> Any:
    from_tokens = parse_pointer(from_pointer)
    tokens = parse_pointer(pointer)
    if len(tokens) > len(from_tokens) and tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"cannot move {from_pointer!r} into its own descendant {pointer!r}")
    _walk(document, from_tokens, from_pointer)
    if from_tokens == tokens:
        return document
    document, value = _remove(document, from_pointer)
    return _add(document, pointer, value)


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _require(operation: dict, member: str, index: int) -> Any:
    if member not in operation:
        raise JsonPatchError(f"operation {index} ({operation['op']!r}) is missing {member!r}")
    return operation[member]


def _apply_operation(document: Any, operation: Any, index: int) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    op = operation.get("op")
    if not isinstance(op, str):
        raise JsonPatchError(f"operation {index} is missing a string 'op'")
    path = _require(operation, "path", index)
    if op == "add":
        return _add(document, path, copy.deepcopy(_require(operation, "value", index)))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(_require(operation, "value", index)))
    if op == "move":
        return _move(document, _require(operation, "from", index), path)
    if op == "copy":
        value = resolve_pointer(document, _require(operation, "from", index))
        return _add(document, path, copy.deepcopy(value))
    if op == "test":
        expected = _require(operation, "value", index)
        if not _json_equal(resolve_pointer(document, path), expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    raise JsonPatchError(f"operation {index} has unknown op {op!r}")


def apply_patch(document: Any, patch: list) -> Any:
    """Return ``document`` with ``patch`` applied, leaving the input untouched.

    The patch is all-or-nothing: on any failure :class:`JsonPatchError` is
    raised and no partial result is exposed.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        working = _apply_operation(working, operation, index)
    return working
