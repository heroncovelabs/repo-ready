"""Apply RFC 6902 JSON Patch documents with atomic rollback.

Paths are RFC 6901 JSON Pointers: ``""`` addresses the whole document and
every other pointer is a sequence of ``/``-prefixed reference tokens in which
``~1`` stands for ``/`` and ``~0`` for ``~``.  Any other ``~`` escape is
rejected.  Array tokens must be ``0`` or a decimal number without leading
zeros; ``-`` (one past the last element) is accepted only as an ``add``
target.

:func:`apply_patch` never mutates its arguments.  Operations run against a
deep copy of the document, so if any operation fails -- including a ``test``
whose value does not match -- a :class:`JsonPatchError` is raised and the
caller's document is left exactly as it was.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any, Dict, List, Union

Container = Union[Dict[str, Any], List[Any]]

_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_ESCAPE_RE = re.compile(r"~(?![01])")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_NEEDS_VALUE = ("add", "replace", "test")
_NEEDS_FROM = ("move", "copy")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch is invalid or cannot be applied."""


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} contains an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    return _resolve(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: List[Dict[str, Any]]) -> Any:
    """Return a patched copy of ``document``; raise :class:`JsonPatchError` on failure.

    The patch is applied all-or-nothing: the input document is never mutated.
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


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown op {op!r}")
    if "path" not in operation:
        raise JsonPatchError(f"{op!r} requires 'path'")
    path = operation["path"]
    tokens = parse_pointer(path)
    if op in _NEEDS_VALUE and "value" not in operation:
        raise JsonPatchError(f"{op!r} requires 'value'")
    if op in _NEEDS_FROM:
        if "from" not in operation:
            raise JsonPatchError(f"{op!r} requires 'from'")
        source = operation["from"]
        from_tokens = parse_pointer(source)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        _resolve(document, tokens, path)
        if not tokens:
            return copy.deepcopy(operation["value"])
        _remove(document, tokens, path)
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "move":
        if from_tokens == tokens:
            _resolve(document, from_tokens, source)
            return document
        if from_tokens == tokens[: len(from_tokens)]:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        value = _remove(document, from_tokens, source)
        return _add(document, tokens, value, path)
    if op == "copy":
        value = copy.deepcopy(_resolve(document, from_tokens, source))
        return _add(document, tokens, value, path)
    actual = _resolve(document, tokens, path)
    if not _json_equal(actual, operation["value"]):
        raise JsonPatchError(f"test failed at {path!r}")
    return document


def _resolve(document: Any, tokens: List[str], pointer: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path {pointer!r} not found: missing key {token!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_list_index(current, token, pointer, allow_end=False)]
        else:
            raise JsonPatchError(f"path {pointer!r} not found: cannot traverse a scalar")
    return current


def _parent(document: Any, tokens: List[str], pointer: str) -> Container:
    parent = _resolve(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not an object or array")
    return parent


def _list_index(array: List[Any], token: str, pointer: str, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return len(array)
    if not _INDEX_RE.match(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _add(document: Any, tokens: List[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_list_index(parent, token, pointer, allow_end=True), value)
    return document


def _remove(document: Any, tokens: List[str], pointer: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"path {pointer!r} not found: missing key {token!r}")
        return parent.pop(token)
    return parent.pop(_list_index(parent, token, pointer, allow_end=False))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
