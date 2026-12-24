"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a deep copy of the target
document and returns the patched copy.  The caller's document is never
mutated, so a failing operation rolls the whole patch back atomically: either
every operation succeeds or :class:`JsonPatchError` is raised and the input is
left exactly as it was.

JSON Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to
``/`` and ``~0`` to ``~`` (in that order) and rejects any other ``~`` escape.
Array indices must be ``0`` or a decimal number without leading zeros; ``-``
(the element past the end) is accepted only as the target of an ``add``.

Only the Python standard library is used.
"""

import copy
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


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
        index = raw.find("~")
        while index != -1:
            if raw[index + 1 : index + 2] not in ("0", "1"):
                raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
            index = raw.find("~", index + 2)
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references in ``document`` without copying it."""
    return _resolve(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    Raises :class:`JsonPatchError` if any operation is malformed or fails;
    ``document`` is never modified.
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
            raise JsonPatchError(f"{op!r} operation is missing {member!r}")

    path = operation["path"]
    tokens = parse_pointer(path)
    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "remove":
        return _remove(document, tokens, path)
    if op == "replace":
        value = copy.deepcopy(operation["value"])
        if not tokens:
            return value
        return _add(_remove(document, tokens, path), tokens, value, path)
    if op == "test":
        if not _json_equal(_resolve(document, tokens, path), operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = operation["from"]
    from_tokens = parse_pointer(source)
    value = _resolve(document, from_tokens, source)
    if op == "copy":
        return _add(document, tokens, copy.deepcopy(value), path)
    if from_tokens == tokens:
        return document
    if tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    return _add(_remove(document, from_tokens, source), tokens, value, path)


def _resolve(document: Any, tokens: list[str], pointer: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path {pointer!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, pointer, allow_end=False)]
        else:
            raise JsonPatchError(f"path {pointer!r} traverses a scalar value")
    return current


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = _resolve(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not an object or array")
    return parent


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        del parent[token]
    else:
        del parent[_array_index(parent, token, pointer, allow_end=False)]
    return document


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    """Validate an array reference token; ``allow_end`` permits ``-`` and ``len``."""
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError(f"'-' in {pointer!r} does not reference an existing element")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, treating booleans as distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
