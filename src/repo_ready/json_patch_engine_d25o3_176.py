"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document made of
dicts, lists and scalars.  The patch is atomic: operations run against a deep
copy of the input, so if any operation fails a :class:`JsonPatchError` is
raised and the caller's document is left exactly as it was.  The input is
never mutated, even on success; the patched document is returned.

JSON Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to
``/`` and ``~0`` to ``~`` (in that order, so ``~01`` becomes ``~1``) and
rejects any other use of ``~``.  :func:`resolve_pointer` looks a pointer up
without modifying the document.

Array indices must be ``0`` or a decimal integer without leading zeros.  The
``-`` token (past the last element) is only accepted as the target of
``add``.  Missing parents, out-of-range indices and moving a location into
one of its own descendants are all rejected.

Only the Python standard library is used.
"""

import copy
from typing import Any, List

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_REQUIRED_MEMBERS = {
    "add": ("value",),
    "remove": (),
    "replace": ("value",),
    "move": ("from",),
    "copy": ("from",),
    "test": ("value",),
}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or an operation cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> List[str]:
    """Split ``pointer`` into unescaped reference tokens.

    The empty string refers to the whole document and yields no tokens.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        position = raw.find("~")
        while position != -1:
            if raw[position + 1 : position + 2] not in ("0", "1"):
                raise JsonPointerError(f"invalid escape in pointer {pointer!r}")
            position = raw.find("~", position + 2)
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    return _get(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: List[dict]) -> Any:
    """Return ``document`` with ``patch`` applied, leaving the input untouched.

    All operations succeed or none take effect: on the first failure a
    :class:`JsonPatchError` is raised and the working copy is discarded.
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
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown op {op!r}")
    if not isinstance(operation.get("path"), str):
        raise JsonPatchError(f"{op} requires a string 'path'")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op} requires '{member}'")
        if member == "from" and not isinstance(operation["from"], str):
            raise JsonPatchError(f"{op} requires a string 'from'")

    path = operation["path"]
    tokens = parse_pointer(path)
    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "test":
        actual = _get(document, tokens, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = operation["from"]
    source_tokens = parse_pointer(source)
    if op == "move":
        if source_tokens == tokens:
            _get(document, source_tokens, source)
            return document
        if tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        value = _remove(document, source_tokens, source)
        return _add(document, tokens, value, path)
    value = copy.deepcopy(_get(document, source_tokens, source))
    return _add(document, tokens, value, path)


def _get(document: Any, tokens: List[str], pointer: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPointerError(f"member {token!r} not found for {pointer!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, pointer, allow_end=False)]
        else:
            raise JsonPointerError(f"cannot traverse into a scalar for {pointer!r}")
    return current


def _parent(document: Any, tokens: List[str], pointer: str) -> Any:
    parent = _get(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return parent


def _array_index(array: list, token: str, pointer: str, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPointerError(f"'-' is not a valid index here for {pointer!r}")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range for {pointer!r}")
    return index


def _add(document: Any, tokens: List[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    else:
        parent.insert(_array_index(parent, key, pointer, allow_end=True), value)
    return document


def _remove(document: Any, tokens: List[str], pointer: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found for {pointer!r}")
        return parent.pop(key)
    return parent.pop(_array_index(parent, key, pointer, allow_end=False))


def _replace(document: Any, tokens: List[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found for {pointer!r}")
        parent[key] = value
    else:
        parent[_array_index(parent, key, pointer, allow_end=False)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, treating booleans as distinct from numbers."""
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
