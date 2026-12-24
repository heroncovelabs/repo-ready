"""Apply RFC 6902 JSON Patch documents with atomic rollback.

Paths are RFC 6901 JSON Pointers: ``""`` addresses the whole document and
every other pointer is a sequence of ``/``-prefixed reference tokens in which
``~1`` decodes to ``/`` and ``~0`` decodes to ``~``.  Any other ``~`` sequence
is rejected.

Array reference tokens must be ``0`` or a decimal number without leading
zeros.  The special token ``-`` (one past the last element) is only accepted
as the target of ``add`` (and therefore of ``move``/``copy``).

:func:`apply_patch` never mutates its input.  Operations run against a deep
copy that is returned only when every operation succeeds, so a failure at any
step (including a failed ``test``) leaves the caller with the original,
untouched document.  Failures raise :class:`JsonPatchError`.

Only the Python standard library is used.
"""

import copy
from typing import Any, List, Mapping, Tuple

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_VALUE_OPS = ("add", "replace", "test")
_FROM_OPS = ("move", "copy")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch is invalid or cannot be applied."""


def parse_pointer(pointer: str) -> List[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        stripped = raw.replace("~0", "").replace("~1", "")
        if "~" in stripped:
            raise JsonPatchError(f"invalid escape sequence in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` inside ``document`` without mutating it."""
    current = document
    for token in parse_pointer(pointer):
        current = _child(current, token, pointer)
    return current


def apply_patch(document: Any, patch: List[Mapping[str, Any]]) -> Any:
    """Return a new document with every operation in ``patch`` applied.

    The input document is never modified; if any operation fails the whole
    patch is abandoned and :class:`JsonPatchError` is raised.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if "path" not in operation:
        raise JsonPatchError("missing 'path'")
    path = operation["path"]
    if op in _VALUE_OPS and "value" not in operation:
        raise JsonPatchError(f"'{op}' requires 'value'")
    if op in _FROM_OPS and "from" not in operation:
        raise JsonPatchError(f"'{op}' requires 'from'")

    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        document, _ = _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "move":
        source = operation["from"]
        from_tokens = parse_pointer(source)
        path_tokens = parse_pointer(path)
        if from_tokens == path_tokens:
            resolve_pointer(document, source)
            return document
        if path_tokens[: len(from_tokens)] == from_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        document, value = _remove(document, source)
        return _add(document, path, value)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, operation["from"]))
        return _add(document, path, value)
    if op == "test":
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    raise JsonPatchError(f"unknown op {op!r}")


def _add(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        index = len(parent) if key == "-" else _array_index(key, pointer)
        if index > len(parent):
            raise JsonPatchError(f"index {index} out of range in {pointer!r}")
        parent.insert(index, value)
    else:
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return document


def _replace(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    _child(parent, key, pointer)
    if isinstance(parent, list):
        parent[_array_index(key, pointer)] = value
    else:
        parent[key] = value
    return document


def _remove(document: Any, pointer: str) -> Tuple[Any, Any]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        return document, parent.pop(key)
    if isinstance(parent, list):
        index = _array_index(key, pointer)
        if index >= len(parent):
            raise JsonPatchError(f"index {index} out of range in {pointer!r}")
        return document, parent.pop(index)
    raise JsonPatchError(f"parent of {pointer!r} is not a container")


def _parent(document: Any, tokens: List[str], pointer: str) -> Any:
    current = document
    for token in tokens[:-1]:
        current = _child(current, token, pointer)
    return current


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        return container[token]
    if isinstance(container, list):
        index = _array_index(token, pointer)
        if index >= len(container):
            raise JsonPatchError(f"index {index} out of range in {pointer!r}")
        return container[index]
    raise JsonPatchError(f"cannot traverse into scalar at {pointer!r}")


def _array_index(token: str, pointer: str) -> int:
    if token == "-":
        raise JsonPatchError(f"'-' is not a valid index here in {pointer!r}")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    return int(token)


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's ``True == 1`` coercion."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
