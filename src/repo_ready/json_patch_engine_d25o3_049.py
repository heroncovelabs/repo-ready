"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a deep copy of the input
document and returns the patched copy.  The caller's document is never
mutated.  Application is atomic: if any operation fails, a
:class:`JsonPatchError` is raised and none of the earlier operations are
visible, because the partially patched working copy is discarded.

JSON Pointers are parsed by :func:`parse_pointer`.  A pointer is either the
empty string (the whole document) or a sequence of ``/``-prefixed reference
tokens in which ``~1`` decodes to ``/`` and ``~0`` decodes to ``~``.  Any
other use of ``~`` is rejected.

Array indices must be ``0`` or a decimal number without leading zeros.  The
``-`` token (one past the last element) is only accepted as the target of
``add`` (and of the ``add`` half of ``move``/``copy``).  Parents must exist,
and ``move`` may not relocate a value into one of its own descendants.

The ``test`` operation compares values by JSON semantics: booleans are never
equal to numbers, and objects compare without regard to member order.

Only the Python standard library is used.
"""

import copy
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        index = raw.find("~")
        while index != -1:
            if raw[index + 1 : index + 2] not in ("0", "1"):
                raise JsonPatchError(f"invalid '~' escape in pointer: {pointer!r}")
            index = raw.find("~", index + 2)
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` inside ``document`` without copying it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    Raises :class:`JsonPatchError` if any operation is malformed or fails;
    in that case no change from the patch is observable.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position} failed: {exc}") from exc
    return working


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown op: {op!r}")
    path = _required(operation, "path", str)
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_required(operation, "value")), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        value = copy.deepcopy(_required(operation, "value"))
        if not tokens:
            return value
        parent = _parent(document, tokens, path)
        _child(parent, tokens[-1], path)
        if isinstance(parent, list):
            parent[_index(parent, tokens[-1], path)] = value
        else:
            parent[tokens[-1]] = value
        return document
    if op == "test":
        expected = _required(operation, "value")
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    from_path = _required(operation, "from", str)
    from_tokens = parse_pointer(from_path)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, from_path))
        return _add(document, tokens, value, path)
    # move
    if from_tokens == tokens:
        resolve_pointer(document, from_path)
        return document
    if tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"cannot move {from_path!r} into its own descendant {path!r}")
    value = _remove(document, from_tokens, from_path)
    return _add(document, tokens, value, path)


def _required(operation: dict[str, Any], member: str, kind: type | None = None) -> Any:
    if member not in operation:
        raise JsonPatchError(f"missing {member!r} member")
    value = operation[member]
    if kind is not None and not isinstance(value, kind):
        raise JsonPatchError(f"{member!r} must be a {kind.__name__}")
    return value


def _add(document: Any, tokens: list[str], value: Any, path: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, path)
    token = tokens[-1]
    if isinstance(parent, list):
        if token == "-":
            parent.append(value)
        else:
            parent.insert(_index(parent, token, path, allow_end=True), value)
    else:
        parent[token] = value
    return document


def _remove(document: Any, tokens: list[str], path: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, path)
    _child(parent, tokens[-1], path)
    if isinstance(parent, list):
        return parent.pop(_index(parent, tokens[-1], path))
    return parent.pop(tokens[-1])


def _parent(document: Any, tokens: list[str], path: str) -> Any:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, path)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {path!r} is not a container")
    return parent


def _child(container: Any, token: str, path: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found in {path!r}")
        return container[token]
    if isinstance(container, list):
        return container[_index(container, token, path)]
    raise JsonPatchError(f"cannot traverse into a scalar at {path!r}")


def _index(array: list[Any], token: str, path: str, allow_end: bool = False) -> int:
    if token == "-":
        raise JsonPatchError(f"'-' is not a valid index here: {path!r}")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} in {path!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {path!r}")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right
