"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of patch operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) and returns the patched
document.  Patching is atomic: every operation runs against a private deep
copy of the input, so if any operation fails a :class:`JsonPatchError` is
raised, the partially patched copy is discarded and the caller's document is
left exactly as it was.  The caller's document and the patch are never
mutated, and the result shares no mutable state with either.

JSON Pointers are parsed by :func:`parse_pointer`: ``""`` addresses the whole
document, every other pointer must start with ``/``, and inside a reference
token ``~1`` decodes to ``/`` and ``~0`` to ``~``.  Any other use of ``~`` is
rejected.  Array indices must be ``0`` or a decimal integer without leading
zeros that addresses an existing element; ``-`` (one past the last element)
and the index equal to the array length are only accepted as an ``add``
target.  A pointer whose parent does not exist, or which tries to descend
into a scalar, is an error.  ``move`` refuses to move a location into one of
its own descendants.

``test`` compares values with JSON semantics: ``1`` equals ``1.0`` but
booleans never equal numbers, and object member order does not matter.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a pointer is invalid or a patch operation cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE.search(raw):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return a deep copy of the value ``pointer`` references in ``document``."""
    return copy.deepcopy(_get(document, parse_pointer(pointer)))


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return ``document`` with every operation in ``patch`` applied, atomically."""
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            # The working copy is dropped here, which rolls back every
            # operation applied so far; the caller's document was never touched.
            raise JsonPatchError(f"operation {index}: {exc}") from exc
    return working


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in OPERATIONS:
        raise JsonPatchError(f"unknown op {op!r}")
    tokens = parse_pointer(_member(operation, "path"))

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_member(operation, "value")))
    if op == "remove":
        _remove(document, tokens)
        return document
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(_member(operation, "value")))
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(_get(document, tokens), expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document

    from_tokens = parse_pointer(_member(operation, "from"))
    if op == "copy":
        return _add(document, tokens, copy.deepcopy(_get(document, from_tokens)))
    # op == "move"
    if from_tokens == tokens:
        _get(document, from_tokens)
        return document
    if tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    return _add(document, tokens, _remove(document, from_tokens))


def _member(operation: dict[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"{operation['op']!r} operation is missing {name!r}")
    return operation[name]


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return length
        raise JsonPatchError("array index '-' is only valid as an add target")
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range for length {length}")
    return index


def _get(document: Any, tokens: list[str]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"member {token!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(token, len(current), allow_end=False)]
        else:
            raise JsonPatchError(f"cannot traverse into {type(current).__name__} at {token!r}")
    return current


def _parent(document: Any, tokens: list[str]) -> tuple[dict[str, Any] | list[Any], str]:
    parent = _get(document, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {tokens[-1]!r} is a {type(parent).__name__}, not a container")
    return parent, tokens[-1]


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _parent(document, tokens)
    if isinstance(parent, dict):
        parent[key] = value
    else:
        parent.insert(_array_index(key, len(parent), allow_end=True), value)
    return document


def _remove(document: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent, key = _parent(document, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        return parent.pop(key)
    return parent.pop(_array_index(key, len(parent), allow_end=False))


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _parent(document, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        parent[key] = value
    else:
        parent[_array_index(key, len(parent), allow_end=False)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return type(left) is type(right) and left == right
