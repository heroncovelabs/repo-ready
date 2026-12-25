"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` takes a JSON document (dicts, lists and scalars as
produced by :mod:`json`) and a list of operation objects, and returns the
patched document.  The caller's document is never mutated: operations run
against a deep copy, so a failure in any operation discards every change made
by the earlier ones (atomic rollback) and raises :class:`JsonPatchError`.

Supported operations are ``add``, ``remove``, ``replace``, ``move``, ``copy``
and ``test``.  Pointers are parsed by :func:`parse_pointer`, which unescapes
``~1`` to ``/`` and ``~0`` to ``~`` and rejects any other ``~`` sequence.
Array indices must be ``0`` or a decimal without leading zeros; ``-`` (one
past the last element) is accepted only as the target of ``add``.  The
``test`` operation compares values by JSON semantics: numbers compare by
value (``1`` equals ``1.0``) but booleans never equal numbers.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")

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
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE_RE.search(token):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references in ``document`` without copying it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return ``document`` with every operation in ``patch`` applied.

    The input document is left untouched; if any operation fails, no partial
    result escapes and :class:`JsonPatchError` is raised.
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
    if not isinstance(op, str) or op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} requires member {member!r}")

    path = operation["path"]
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = operation["from"]
    if op == "move":
        if source == path:
            resolve_pointer(document, source)
            return document
        source_tokens = parse_pointer(source)
        if parse_pointer(path)[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        return _add(document, path, _remove(document, source))
    value = copy.deepcopy(resolve_pointer(document, source))
    return _add(document, path, value)


def _add(document: Any, path: str, value: Any) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        return value
    parent = _parent(document, tokens, path)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif key == "-":
        parent.append(value)
    else:
        parent.insert(_index(key, len(parent) + 1, path), value)
    return document


def _remove(document: Any, path: str) -> Any:
    """Remove the value at ``path`` from ``document`` in place and return it."""
    tokens = parse_pointer(path)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, path)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} not found at {path!r}")
        return parent.pop(key)
    return parent.pop(_index(key, len(parent), path))


def _replace(document: Any, path: str, value: Any) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        return value
    parent = _parent(document, tokens, path)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} not found at {path!r}")
        parent[key] = value
    else:
        parent[_index(key, len(parent), path)] = value
    return document


def _parent(document: Any, tokens: list[str], path: str) -> Any:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, path)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {path!r} is not an object or array")
    return parent


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found while resolving {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, len(container), pointer)]
    raise JsonPatchError(f"cannot traverse into a scalar while resolving {pointer!r}")


def _index(token: str, limit: int, pointer: str) -> int:
    """Parse an array index token that must be below ``limit``."""
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    if index >= limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right
