"""Apply RFC 6902 JSON Patch documents addressed by RFC 6901 JSON Pointers.

A patch is a list of operation objects, each with an ``op`` member naming one
of ``add``, ``remove``, ``replace``, ``move``, ``copy`` or ``test``, a
``path`` pointer, and ``value`` (``add``, ``replace``, ``test``) or ``from``
(``move``, ``copy``) as required by the operation.

Pointers
--------
``""`` addresses the whole document; any other pointer must start with ``/``.
Within a reference token ``~1`` decodes to ``/`` and ``~0`` to ``~``; any other
use of ``~`` is rejected.  Array indices must be ``0`` or a decimal number
without leading zeros.  The ``-`` token (one past the last element) is only
accepted as the target of ``add``.

Atomicity
---------
:func:`apply_patch` never mutates the caller's document.  Operations run on a
deep copy, and the copy is only returned once every operation has succeeded,
so a failure at any step (including a failed ``test``) leaves no partial
result behind.  All failures raise :class:`JsonPatchError`.

Only the Python standard library is used.
"""

import copy
from typing import Any

__all__ = [
    "JsonPatchError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_VALUE_OPS = frozenset({"add", "replace", "test"})
_FROM_OPS = frozenset({"move", "copy"})


class JsonPatchError(ValueError):
    """Raised for malformed pointers, malformed patches or failed operations."""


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
        _check_escapes(pointer, raw)
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _check_escapes(pointer: str, raw: str) -> None:
    index = raw.find("~")
    while index != -1:
        if raw[index + 1 : index + 2] not in ("0", "1"):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        index = raw.find("~", index + 2)


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` without modifying ``document``."""
    return _get(document, parse_pointer(pointer), pointer)


def _get(document: Any, tokens: list[str], pointer: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path {pointer!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, pointer, allow_end=False)]
        else:
            raise JsonPatchError(f"path {pointer!r} traverses a non-container value")
    return current


def _array_index(array: list, token: str, pointer: str, *, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError(f"path {pointer!r} uses '-' where an existing element is required")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"path {pointer!r} has invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"path {pointer!r} array index {index} is out of range")
    return index


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    try:
        parent = _get(document, tokens[:-1], pointer)
    except JsonPatchError as exc:
        raise JsonPatchError(f"parent of path {pointer!r} does not exist") from exc
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of path {pointer!r} is not an object or array")
    return parent


def _add(document: Any, tokens: list[str], pointer: str, value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_array_index(parent, tokens[-1], pointer, allow_end=True), value)
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        return parent.pop(tokens[-1])
    return parent.pop(_array_index(parent, tokens[-1], pointer, allow_end=False))


def _replace(document: Any, tokens: list[str], pointer: str, value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        parent[tokens[-1]] = value
    else:
        parent[_array_index(parent, tokens[-1], pointer, allow_end=False)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _apply_operation(document: Any, operation: Any, position: int) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {position} must be an object")
    op = operation.get("op")
    if op not in _VALUE_OPS | _FROM_OPS | {"remove"}:
        raise JsonPatchError(f"operation {position} has unknown op {op!r}")
    if "path" not in operation:
        raise JsonPatchError(f"operation {position} ({op}) is missing 'path'")
    if op in _VALUE_OPS and "value" not in operation:
        raise JsonPatchError(f"operation {position} ({op}) is missing 'value'")
    if op in _FROM_OPS and "from" not in operation:
        raise JsonPatchError(f"operation {position} ({op}) is missing 'from'")

    path = operation["path"]
    tokens = parse_pointer(path)
    if op == "add":
        return _add(document, tokens, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        return _replace(document, tokens, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_get(document, tokens, path), operation["value"]):
            raise JsonPatchError(f"test failed at path {path!r}")
        return document

    source = operation["from"]
    source_tokens = parse_pointer(source)
    if op == "copy":
        value = copy.deepcopy(_get(document, source_tokens, source))
        return _add(document, tokens, path, value)
    if source_tokens == tokens:
        _get(document, source_tokens, source)
        return document
    if tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value = _remove(document, source_tokens, source)
    return _add(document, tokens, path, value)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return ``document`` with ``patch`` applied, leaving the input untouched.

    Either every operation succeeds and the patched copy is returned, or
    :class:`JsonPatchError` is raised and nothing observable has changed.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        working = _apply_operation(working, operation, position)
    return working
