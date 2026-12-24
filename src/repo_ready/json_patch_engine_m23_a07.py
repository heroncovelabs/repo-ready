"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  Patching is atomic: every operation runs against a deep
copy of the input, so if any operation fails a :class:`JsonPatchError` is
raised, the partially patched copy is discarded and the caller's document is
left exactly as it was.

Pointers are parsed by :func:`parse_pointer`.  ``~1`` decodes to ``/`` and
``~0`` to ``~`` (in that order, so ``~01`` is ``~1``); any other ``~``
sequence is rejected.  Array indices must be ``0`` or a decimal number without
leading zeros, and ``-`` (one past the end) is only accepted as the target of
``add``.  Adding requires the parent container to exist, and ``move`` refuses
to move a location into one of its own descendants.

``test`` compares values with JSON semantics: ``1`` equals ``1.0`` but
booleans never equal numbers, and arrays and objects compare structurally.

Only the Python standard library is used.
"""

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
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return ``document`` with ``patch`` applied; the input is never mutated.

    Raises :class:`JsonPatchError` if the patch is malformed or any operation
    fails, in which case no change from earlier operations is kept.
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
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} requires {member!r}")
    path = operation["path"]
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        _remove(document, tokens, path, allow_root=True)
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "test":
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = operation["from"]
    from_tokens = parse_pointer(source)
    if op == "move":
        if from_tokens == tokens:
            resolve_pointer(document, source)
            return document
        if tokens[: len(from_tokens)] == from_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        value = _remove(document, from_tokens, source)
    else:
        value = copy.deepcopy(resolve_pointer(document, source))
    return _add(document, tokens, value, path)


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer)]
    raise JsonPatchError(f"cannot traverse into a scalar at {pointer!r}")


def _array_index(array: list[Any], token: str, pointer: str, allow_end: bool = False) -> int:
    if token == "-" and allow_end:
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return parent


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_array_index(parent, tokens[-1], pointer, allow_end=True), value)
    return document


def _remove(document: Any, tokens: list[str], pointer: str, allow_root: bool = False) -> Any:
    if not tokens:
        if not allow_root:
            raise JsonPatchError("cannot remove the document root")
        return document
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"member {tokens[-1]!r} not found in {pointer!r}")
        return parent.pop(tokens[-1])
    return parent.pop(_array_index(parent, tokens[-1], pointer))


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right
