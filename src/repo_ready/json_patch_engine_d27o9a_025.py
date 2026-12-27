"""Apply RFC 6902 JSON patches to in-memory JSON values."""

from __future__ import annotations

import re
from typing import Any

class JsonPatchError(ValueError):
    """A malformed patch or an operation that cannot be applied."""

PatchError = JsonPatchError

_ABSENT = object()
_BAD_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})

def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Decode an RFC 6901 JSON Pointer string into reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError("JSON Pointer must be a string")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError("nonempty JSON Pointer must start with '/'")

    tokens = pointer[1:].split("/")
    if any(_BAD_ESCAPE.search(token) for token in tokens):
        raise JsonPatchError("invalid '~' escape in JSON Pointer")
    return tuple(token.replace("~1", "/").replace("~0", "~") for token in tokens)

def _clone(value: Any) -> Any:
    # JSON values are trees. Copy each occurrence independently even if a
    # caller reused the same Python container in multiple places.
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return value

def _array_index(token: str, length: int, *, insert: bool = False) -> int:
    if insert and token == "-":
        return length
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")

    # Reject oversized indices before converting arbitrary-length strings.
    if len(token) > len(str(length)):
        raise JsonPatchError("array index out of bounds")
    index = int(token)
    if index > length or (index == length and not insert):
        raise JsonPatchError("array index out of bounds")
    return index

def _location(
    parent: Any, token: str, *, insert: bool = False
) -> str | int:
    if isinstance(parent, dict):
        if not insert and token not in parent:
            raise JsonPatchError(f"object member {token!r} does not exist")
        return token
    if isinstance(parent, list):
        return _array_index(token, len(parent), insert=insert)
    if parent is _ABSENT:
        raise JsonPatchError("document does not exist")
    raise JsonPatchError("cannot traverse a scalar JSON value")

def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    if document is _ABSENT:
        raise JsonPatchError("document does not exist")
    for token in tokens:
        document = document[_location(document, token)]
    return document

def _add(document: Any, tokens: tuple[str, ...], value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve(document, tokens[:-1])
    key = _location(parent, tokens[-1], insert=True)
    if isinstance(parent, list):
        parent.insert(key, value)
    else:
        parent[key] = value
    return document

def _remove(document: Any, tokens: tuple[str, ...]) -> tuple[Any, Any]:
    if not tokens:
        return _ABSENT, _resolve(document, tokens)
    parent = _resolve(document, tokens[:-1])
    key = _location(parent, tokens[-1])
    return document, parent.pop(key)

def _replace(document: Any, tokens: tuple[str, ...], value: Any) -> Any:
    if not tokens:
        _resolve(document, tokens)
        return value
    parent = _resolve(document, tokens[:-1])
    key = _location(parent, tokens[-1])
    parent[key] = value
    return document

def _equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _equal(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right

def _member(operation: dict[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"missing required member {name!r}")
    return operation[name]

def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = _member(operation, "op")
    if not isinstance(op, str) or op not in _OPERATIONS:
        raise JsonPatchError(f"unknown operation {op!r}")
    path = parse_pointer(_member(operation, "path"))

    if op == "add":
        return _add(document, path, _clone(_member(operation, "value")))
    if op == "remove":
        document, _ = _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, _clone(_member(operation, "value")))
    if op == "test":
        expected = _member(operation, "value")
        if not _equal(_resolve(document, path), expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(_member(operation, "from"))
    if op == "copy":
        return _add(document, path, _clone(_resolve(document, source)))

    if len(source) < len(path) and path[:len(source)] == source:
        raise JsonPatchError("cannot move a value into its own descendant")
    document, value = _remove(document, source)
    return _add(document, path, value)

def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return the patched JSON value, without mutating the document or patch.

    Raise JsonPatchError on failure; no intermediate result is exposed.
    Removing the root leaves no document, represented by None on return.
    Within a patch, an absent root is distinct from a JSON null root.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("JSON Patch must be an array")
    result = _clone(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from exc
    return None if result is _ABSENT else result
