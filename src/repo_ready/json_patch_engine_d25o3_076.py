"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The patch is atomic: operations run against a deep copy
of the input, so if any operation fails a :class:`JsonPatchError` is raised
and the caller's document is left exactly as it was.

Pointers are parsed by :func:`parse_pointer`, which validates the leading
``/`` and decodes the ``~1`` (``/``) and ``~0`` (``~``) escapes; any other use
of ``~`` is rejected.  Array indices must be ``0`` or a decimal number without
leading zeros; ``-`` (the element past the end) is accepted only as the
target of ``add``.  ``move`` rejects a ``from`` location that is a proper
prefix of ``path``, since an object cannot be moved into its own child.

Only the Python standard library is used.
"""

import copy
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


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
    return [_unescape(token, pointer) for token in pointer[1:].split("/")]


def _unescape(token: str, pointer: str) -> str:
    parts = token.split("~")
    for part in parts[1:]:
        if not part or part[0] not in "01":
            raise JsonPatchError(f"invalid '~' escape in pointer {pointer!r}")
    # Decoding ~1 before ~0 would turn "~01" into "/" instead of "~1".
    return token.replace("~1", "/").replace("~0", "~")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Either every operation succeeds or :class:`JsonPatchError` is raised and
    nothing observable changes; ``document`` itself is never mutated.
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


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _member(operation, "path")

    if op == "add":
        return _add(document, path, copy.deepcopy(_member(operation, "value")))
    if op == "remove":
        return _remove(document, path)
    if op == "replace":
        value = copy.deepcopy(_member(operation, "value"))
        if path == "":
            return value
        _remove(document, path)
        return _add(document, path, value)
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(resolve_pointer(document, path), expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = _member(operation, "from")
    if op == "copy":
        return _add(document, path, copy.deepcopy(resolve_pointer(document, source)))
    # move
    source_tokens = parse_pointer(source)
    path_tokens = parse_pointer(path)
    if source_tokens == path_tokens:
        resolve_pointer(document, source)
        return document
    if path_tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value = resolve_pointer(document, source)
    document = _remove(document, source)
    return _add(document, path, value)


def _member(operation: dict[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"{operation.get('op')!r} operation is missing {name!r}")
    if name in ("path", "from") and not isinstance(operation[name], str):
        raise JsonPatchError(f"{name!r} must be a string")
    return operation[name]


def _split_parent(document: Any, pointer: str) -> tuple[Any, str | None]:
    """Return the container holding ``pointer`` and its last token.

    The token is ``None`` when ``pointer`` refers to the whole document.
    """
    tokens = parse_pointer(pointer)
    if not tokens:
        return None, None
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not an object or array")
    return parent, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    parent, token = _split_parent(document, pointer)
    if token is None:
        return value
    if isinstance(parent, dict):
        parent[token] = value
    elif token == "-":
        parent.append(value)
    else:
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    return document


def _remove(document: Any, pointer: str) -> Any:
    parent, token = _split_parent(document, pointer)
    if token is None:
        raise JsonPatchError("cannot remove the whole document")
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        del parent[token]
    else:
        del parent[_array_index(parent, token, pointer, allow_end=False)]
    return document


def _child(value: Any, token: str, pointer: str) -> Any:
    if isinstance(value, dict):
        if token not in value:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        return value[token]
    if isinstance(value, list):
        return value[_array_index(value, token, pointer, allow_end=False)]
    raise JsonPatchError(f"path {pointer!r} traverses a non-container value")


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's ``True == 1`` conflation."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    numbers = (int, float)
    comparable = type(left) is type(right) or (
        isinstance(left, numbers) and isinstance(right, numbers)
    )
    return comparable and left == right
