"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The caller's document and patch are never mutated: the
operations run against a deep copy, so a failing operation discards every
change made by the operations before it (atomic rollback) and the error
propagates as :class:`JsonPatchError`.

Pointers are parsed by :func:`parse_pointer`.  ``~1`` decodes to ``/`` and
``~0`` to ``~`` (in that order, so ``~01`` is the literal ``~1``); any other
``~`` sequence is rejected.  Array indices must be ``0`` or a decimal number
without leading zeros, and the ``-`` index is accepted only as the target of
``add``, where it appends.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

_MISSING = object()
_BAD_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE.search(raw):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    return _get(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return ``document`` with every operation in ``patch`` applied.

    The input document is left untouched.  If any operation fails, no
    partial result is produced and :class:`JsonPatchError` is raised with the
    index of the failing operation in its message.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from exc
    return result


def _apply_operation(doc: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    path = _member(operation, "path")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(doc, tokens, copy.deepcopy(_member(operation, "value", str_only=False)), path)
    if op == "remove":
        _remove(doc, tokens, path)
        return doc
    if op == "replace":
        value = copy.deepcopy(_member(operation, "value", str_only=False))
        _get(doc, tokens, path)
        if not tokens:
            return value
        parent = _get(doc, tokens[:-1], path)
        parent[_index(parent, tokens[-1], path)] = value
        return doc
    if op == "test":
        expected = _member(operation, "value", str_only=False)
        if not _json_equal(_get(doc, tokens, path), expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return doc
    if op in ("move", "copy"):
        source = _member(operation, "from")
        from_tokens = parse_pointer(source)
        if op == "copy":
            value = copy.deepcopy(_get(doc, from_tokens, source))
            return _add(doc, tokens, value, path)
        if tokens == from_tokens:
            _get(doc, from_tokens, source)
            return doc
        if tokens[: len(from_tokens)] == from_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        value = _remove(doc, from_tokens, source)
        return _add(doc, tokens, value, path)
    raise JsonPatchError(f"unknown op {op!r}")


def _member(operation: dict[str, Any], name: str, str_only: bool = True) -> Any:
    value = operation.get(name, _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"operation is missing {name!r}")
    if str_only and not isinstance(value, str):
        raise JsonPatchError(f"operation member {name!r} must be a string")
    return value


def _index(container: Any, token: str, pointer: str, allow_end: bool = False) -> Any:
    """Return the dict key or validated list index that ``token`` names."""
    if isinstance(container, dict):
        return token
    if not isinstance(container, list):
        raise JsonPatchError(f"{pointer!r} traverses a non-container value")
    if token == "-" and allow_end:
        return len(container)
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    position = int(token)
    limit = len(container) + 1 if allow_end else len(container)
    if position >= limit:
        raise JsonPatchError(f"array index {token!r} out of range in {pointer!r}")
    return position


def _get(doc: Any, tokens: list[str], pointer: str) -> Any:
    current = doc
    for token in tokens:
        key = _index(current, token, pointer)
        if isinstance(current, dict) and key not in current:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        current = current[key]
    return current


def _add(doc: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    try:
        parent = _get(doc, tokens[:-1], pointer)
    except JsonPatchError as exc:
        raise JsonPatchError(f"parent of {pointer!r} does not exist") from exc
    key = _index(parent, tokens[-1], pointer, allow_end=True)
    if isinstance(parent, list):
        parent.insert(key, value)
    else:
        parent[key] = value
    return doc


def _remove(doc: Any, tokens: list[str], pointer: str) -> Any:
    """Delete the value at ``tokens`` from ``doc`` and return it."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    value = _get(doc, tokens, pointer)
    parent = _get(doc, tokens[:-1], pointer)
    del parent[_index(parent, tokens[-1], pointer)]
    return value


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
