"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` never mutates its inputs.  It works on a deep copy of the
target document and returns the patched copy, so any failure part-way through
a patch leaves the caller's document untouched (atomic rollback).

Pointers are validated strictly: only ``~0`` and ``~1`` may follow a ``~``,
array indices must be canonical decimal integers (no sign, no leading zeros),
and ``-`` is accepted only as the append position of ``add``.

Every error raised by this module is a :class:`JsonPatchError`.  Pointer
syntax and resolution problems raise :class:`JsonPointerError`, a subclass.
"""

import copy
import re
from typing import Any, List, Mapping, Optional, Sequence

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_TILDE_RE = re.compile(r"~(?![01])")
_OPS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    ``""`` addresses the whole document and yields ``[]``.  Otherwise the
    pointer must start with ``/``.  ``~1`` decodes to ``/`` and ``~0`` to
    ``~``; any other ``~`` sequence is an error.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_TILDE_RE.search(raw):
            raise JsonPointerError(f"invalid escape sequence in pointer: {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, length: int, allow_end: bool) -> int:
    """Validate an array reference token and return it as an int."""
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index: {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPointerError(f"array index out of range: {index} (length {length})")
    return index


def _child(container: Any, token: str) -> Any:
    """Return the member of ``container`` addressed by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member not found: {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), allow_end=False)]
    raise JsonPointerError(f"cannot traverse into scalar value at {token!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` addresses inside ``document``.

    The document is not modified and the returned value is not copied.
    """
    current = document
    for token in parse_pointer(pointer):
        current = _child(current, token)
    return current


def _resolve_tokens(document: Any, tokens: Sequence[str]) -> Any:
    current = document
    for token in tokens:
        current = _child(current, token)
    return current


def _add(document: Any, tokens: Sequence[str], value: Any) -> Any:
    """Insert ``value`` at ``tokens``; returns the new root."""
    if not tokens:
        return value
    parent = _resolve_tokens(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(key, len(parent), allow_end=True), value)
    else:
        raise JsonPointerError(f"cannot add into scalar value at {key!r}")
    return document


def _remove(document: Any, tokens: Sequence[str]) -> Any:
    """Delete the member at ``tokens``; returns the new root."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _resolve_tokens(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member not found: {key!r}")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_array_index(key, len(parent), allow_end=False)]
    else:
        raise JsonPointerError(f"cannot remove from scalar value at {key!r}")
    return document


def _replace(document: Any, tokens: Sequence[str], value: Any) -> Any:
    """Overwrite the existing member at ``tokens``; returns the new root."""
    if not tokens:
        return value
    _resolve_tokens(document, tokens)  # the target must already exist
    parent = _resolve_tokens(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    else:
        parent[_array_index(key, len(parent), allow_end=False)] = value
    return document


def _json_equal(actual: Any, expected: Any) -> bool:
    """Compare two JSON values, keeping booleans distinct from numbers."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual is expected
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _json_equal(actual[k], expected[k]) for k in actual
        )
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _json_equal(a, e) for a, e in zip(actual, expected)
        )
    if isinstance(actual, (dict, list)) or isinstance(expected, (dict, list)):
        return False
    return actual == expected


def _require_str(operation: Mapping[str, Any], name: str, op: str) -> str:
    if name not in operation:
        raise JsonPatchError(f"{op!r} operation requires {name!r}")
    value = operation[name]
    if not isinstance(value, str):
        raise JsonPatchError(f"{op!r} operation {name!r} must be a string")
    return value


def _apply_one(document: Any, operation: Any) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("each patch operation must be an object")
    op = operation.get("op")
    if op not in _OPS:
        raise JsonPatchError(f"unsupported patch operation: {op!r}")
    path = parse_pointer(_require_str(operation, "path", op))

    if op in ("add", "replace", "test"):
        if "value" not in operation:
            raise JsonPatchError(f"{op!r} operation requires 'value'")
        value = copy.deepcopy(operation["value"])

    if op == "add":
        return _add(document, path, value)
    if op == "replace":
        return _replace(document, path, value)
    if op == "remove":
        return _remove(document, path)
    if op == "test":
        actual = _resolve_tokens(document, path)
        if not _json_equal(actual, value):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document

    from_tokens = parse_pointer(_require_str(operation, "from", op))
    if op == "copy":
        value = copy.deepcopy(_resolve_tokens(document, from_tokens))
        return _add(document, path, value)

    # op == "move"
    if len(from_tokens) < len(path) and path[: len(from_tokens)] == from_tokens:
        raise JsonPatchError("cannot move a location into one of its own children")
    value = _resolve_tokens(document, from_tokens)
    document = _remove(document, from_tokens)
    return _add(document, path, value)


def apply_patch(document: Any, patch: Optional[Sequence[Any]]) -> Any:
    """Apply an RFC 6902 ``patch`` to ``document`` and return the result.

    The inputs are never modified.  If any operation fails, a
    :class:`JsonPatchError` is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for operation in patch:
        result = _apply_one(result, operation)
    return result
