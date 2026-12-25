"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The caller's document and patch are never mutated: all
operations run against a private deep copy, and patch values are copied before
they are inserted.  Application is atomic: if any operation fails, the working
copy is discarded and :class:`JsonPatchError` is raised, so the caller still
holds the untouched original.

Pointers follow RFC 6901: ``""`` addresses the whole document, every other
pointer starts with ``/``, and ``~1`` and ``~0`` decode to ``/`` and ``~``
(in that order, so ``~01`` is the literal ``~1``).  Any other ``~`` escape is
rejected.  Array indices must be ``0`` or a decimal number without leading
zeros; ``-`` (one past the last element) is only accepted as an ``add``
target.  Parents must exist, and ``move`` may not relocate a value into one of
its own descendants.

``test`` compares values with JSON semantics: ``1`` equals ``1.0`` but
booleans never equal numbers, and objects compare without regard to key order.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a pointer is malformed or a patch operation cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw):
            raise JsonPatchError(f"pointer {pointer!r} contains an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` addresses in ``document`` without copying it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return ``document`` with every operation in ``patch`` applied, or raise.

    The input document is left unchanged whether or not the patch succeeds.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return working


def _apply_operation(doc: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} requires a {member!r} member")
    path = operation["path"]
    tokens = parse_pointer(path)

    if op == "add":
        return _add(doc, tokens, copy.deepcopy(operation["value"]), path)
    if op == "remove":
        _remove(doc, tokens, path)
        return doc
    if op == "replace":
        _child_of_tokens(doc, tokens, path)
        if not tokens:
            return copy.deepcopy(operation["value"])
        _remove(doc, tokens, path)
        return _add(doc, tokens, copy.deepcopy(operation["value"]), path)
    if op == "test":
        actual = _child_of_tokens(doc, tokens, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return doc

    source = operation["from"]
    from_tokens = parse_pointer(source)
    value = _child_of_tokens(doc, from_tokens, source)
    if op == "copy":
        return _add(doc, tokens, copy.deepcopy(value), path)
    if from_tokens == tokens:
        return doc
    if tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    _remove(doc, from_tokens, source)
    return _add(doc, tokens, value, path)


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"pointer {pointer!r}: member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPatchError(f"pointer {pointer!r}: cannot index into a scalar with {token!r}")


def _child_of_tokens(doc: Any, tokens: list[str], pointer: str) -> Any:
    value = doc
    for token in tokens:
        value = _child(value, token, pointer)
    return value


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError(f"pointer {pointer!r}: '-' is only valid for 'add'")
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"pointer {pointer!r}: invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"pointer {pointer!r}: array index {index} out of range")
    return index


def _parent(doc: Any, tokens: list[str], pointer: str) -> Any:
    parent = _child_of_tokens(doc, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"pointer {pointer!r}: parent is not an object or array")
    return parent


def _add(doc: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(doc, tokens, pointer)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_array_index(parent, tokens[-1], pointer, allow_end=True), value)
    return doc


def _remove(doc: Any, tokens: list[str], pointer: str) -> None:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(doc, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"pointer {pointer!r}: member {tokens[-1]!r} not found")
        del parent[tokens[-1]]
    else:
        del parent[_array_index(parent, tokens[-1], pointer, allow_end=False)]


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
