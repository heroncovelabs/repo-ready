"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document made of
dicts, lists and scalars.  The patch is atomic: operations run against a deep
copy of the input, so if any operation fails a :class:`JsonPatchError` is
raised, every earlier operation is discarded and the caller's document is
never mutated.

Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to ``/``
and ``~0`` to ``~`` and rejects any other ``~`` sequence.  Array indices must
be ``0`` or a decimal number without leading zeros; ``-`` (one past the last
element) is only accepted as the target of ``add``.  Missing parents,
out-of-range indices and moving a location into its own descendant are
errors.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or an operation cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or cannot be resolved."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    if _BAD_ESCAPE_RE.search(pointer):
        raise JsonPointerError(f"pointer {pointer!r} contains an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    node = document
    for token in parse_pointer(pointer):
        node = _child(node, token, pointer)
    return node


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    Raises :class:`JsonPatchError` if any operation fails; in that case no
    operation takes effect and ``document`` is left untouched.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    path = _require(operation, "path")
    if op == "add":
        return _add(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        value = copy.deepcopy(_require(operation, "value"))
        if path == "":
            return value
        _remove(document, path)
        return _add(document, path, value)
    if op == "move":
        source = _require(operation, "from")
        if source == path:
            resolve_pointer(document, source)
            return document
        if path.startswith(source + "/"):
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        value = _remove(document, source)
        return _add(document, path, value)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, _require(operation, "from")))
        return _add(document, path, value)
    if op == "test":
        expected = _require(operation, "value")
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, expected):
            raise JsonPatchError(f"test failed at {path!r}: {actual!r} != {expected!r}")
        return document
    raise JsonPatchError(f"unknown op {op!r}")


def _require(operation: dict[str, Any], member: str) -> Any:
    value = operation.get(member, _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"{operation.get('op')!r} operation requires {member!r}")
    if member in ("path", "from"):
        parse_pointer(value)
    return value


def _add(document: Any, path: str, value: Any) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        return value
    parent = _parent(document, tokens, path)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        if token == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(parent, token, path, allow_end=True), value)
    else:
        raise JsonPointerError(f"parent of {path!r} is not a container")
    return document


def _remove(document: Any, path: str) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, path)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found at {path!r}")
        return parent.pop(token)
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, token, path, allow_end=False))
    raise JsonPointerError(f"parent of {path!r} is not a container")


def _parent(document: Any, tokens: list[str], path: str) -> Any:
    node = document
    for token in tokens[:-1]:
        node = _child(node, token, path)
    return node


def _child(node: Any, token: str, pointer: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise JsonPointerError(f"member {token!r} not found at {pointer!r}")
        return node[token]
    if isinstance(node, list):
        return node[_array_index(node, token, pointer, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into a scalar at {pointer!r}")


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    if token == "-":
        raise JsonPointerError(f"'-' is only valid as an add target in {pointer!r}")
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, treating booleans and numbers as distinct types."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    numbers = (int, float)
    same_type = type(left) is type(right) or (isinstance(left, numbers) and isinstance(right, numbers))
    return same_type and left == right
