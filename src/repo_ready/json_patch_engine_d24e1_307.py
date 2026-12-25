"""Apply RFC 6902 JSON Patch documents with atomic rollback.

Paths are RFC 6901 JSON Pointers: ``""`` is the whole document, every other
pointer starts with ``/`` and its reference tokens are unescaped by turning
``~1`` into ``/`` and then ``~0`` into ``~``.  Any other ``~`` sequence is
rejected.  Array tokens must be ``0`` or a decimal number without leading
zeros; ``-`` (one past the last element) is only accepted as an ``add``
target.

:func:`apply_patch` works on a deep copy of the document, so the caller's
document and patch are never mutated.  Operations are applied in order and
the first failing one raises :class:`JsonPatchError`; the partially patched
copy is discarded, which rolls the whole patch back atomically.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references in ``document`` without copying."""
    current = document
    for token in parse_pointer(pointer):
        current = _child(current, token, pointer)
    return current


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return a patched deep copy of ``document``; the input is left untouched."""
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position}: {exc}") from None
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in OPERATIONS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _member(operation, "path")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_member(operation, "value")), path)
    if op == "remove":
        _, document = _remove(document, tokens, path)
        return document
    if op == "replace":
        value = copy.deepcopy(_member(operation, "value"))
        if not tokens:
            return value
        parent = _parent(document, tokens, path)
        key = _existing_key(parent, tokens[-1], path)
        parent[key] = value
        return document
    if op == "test":
        actual = resolve_pointer(document, path)
        expected = _member(operation, "value")
        if not _json_equal(actual, expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = _member(operation, "from")
    source_tokens = parse_pointer(source)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, source))
        return _add(document, tokens, value, path)
    # move
    if source_tokens == tokens:
        resolve_pointer(document, source)
        return document
    if source_tokens == tokens[: len(source_tokens)]:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value, document = _remove(document, source_tokens, source)
    return _add(document, tokens, value, path)


def _member(operation: dict[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"{operation['op']!r} operation is missing {name!r}")
    value = operation[name]
    if name in ("path", "from") and not isinstance(value, str):
        raise JsonPatchError(f"{name!r} must be a string")
    return value


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, list):
        if token == "-":
            parent.append(value)
        else:
            parent.insert(_index(parent, token, pointer, allow_end=True), value)
    else:
        parent[token] = value
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> tuple[Any, Any]:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    key = _existing_key(parent, tokens[-1], pointer)
    return parent.pop(key), document


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not an object or array")
    return parent


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        value = container.get(token, _MISSING)
        if value is _MISSING:
            raise JsonPatchError(f"pointer {pointer!r}: member {token!r} does not exist")
        return value
    if isinstance(container, list):
        return container[_index(container, token, pointer, allow_end=False)]
    raise JsonPatchError(f"pointer {pointer!r}: cannot traverse into a scalar")


def _existing_key(parent: dict[str, Any] | list[Any], token: str, pointer: str) -> Any:
    if isinstance(parent, list):
        return _index(parent, token, pointer, allow_end=False)
    if token not in parent:
        raise JsonPatchError(f"pointer {pointer!r}: member {token!r} does not exist")
    return token


def _index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"pointer {pointer!r}: invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"pointer {pointer!r}: array index {index} out of range")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right
