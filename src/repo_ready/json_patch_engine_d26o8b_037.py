"""Apply RFC 6902 JSON Patch documents with atomic rollback.

Pointers follow RFC 6901: ``""`` is the whole document, every other pointer
starts with ``/`` and its reference tokens are unescaped with ``~1`` -> ``/``
then ``~0`` -> ``~``.  Any other use of ``~`` is rejected.  Array tokens must
be ``0`` or a decimal number without leading zeros; ``-`` (the element past
the end) is only accepted as the target of an ``add``.

:func:`apply_patch` supports the six operations ``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``.  The patch is applied to a deep
copy of the document, so the caller's document and patch values are never
mutated.  If any operation fails, a :class:`JsonPatchError` is raised and the
partially patched copy is discarded: either every operation applies or none
does.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_MISSING = object()
_BAD_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised for malformed patches, invalid pointers or failed operations."""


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
        if _BAD_ESCAPE.search(raw):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    return _resolve(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return a patched deep copy of ``document``; raise on any failure."""
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    path = _member(operation, "path")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_member(operation, "value")), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        value = copy.deepcopy(_member(operation, "value"))
        if not tokens:
            return value
        _remove(document, tokens, path)
        return _add(document, tokens, value, path)
    if op == "test":
        expected = _member(operation, "value")
        actual = _resolve(document, tokens, path)
        if not _json_equal(actual, expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    if op in ("move", "copy"):
        source = _member(operation, "from")
        from_tokens = parse_pointer(source)
        if op == "copy":
            value = copy.deepcopy(_resolve(document, from_tokens, source))
            return _add(document, tokens, value, path)
        if tokens == from_tokens:
            _resolve(document, from_tokens, source)
            return document
        if tokens[: len(from_tokens)] == from_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        value = _remove(document, from_tokens, source)
        return _add(document, tokens, value, path)
    raise JsonPatchError(f"unknown op {op!r}")


def _member(operation: dict[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation {operation.get('op')!r} is missing {name!r}")
    value = operation[name]
    if name in ("path", "from") and not isinstance(value, str):
        raise JsonPatchError(f"{name!r} must be a string")
    return value


def _array_index(container: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return len(container)
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        value = container.get(token, _MISSING)
        if value is _MISSING:
            raise JsonPatchError(f"member {token!r} not found in {pointer!r}")
        return value
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into a scalar at {pointer!r}")


def _resolve(document: Any, tokens: list[str], pointer: str) -> Any:
    value = document
    for token in tokens:
        value = _child(value, token, pointer)
    return value


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _resolve(document, tokens[:-1], pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    else:
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _resolve(document, tokens[:-1], pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found in {pointer!r}")
        return parent.pop(token)
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, token, pointer, allow_end=False))
    raise JsonPatchError(f"parent of {pointer!r} is not a container")


def _json_equal(left: Any, right: Any) -> bool:
    """Compare as JSON values, so ``True`` differs from ``1``."""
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
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right
