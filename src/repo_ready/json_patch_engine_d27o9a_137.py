"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The caller's document is never mutated: the patch is
applied to a deep copy, so when any operation fails the copy is discarded and
the original is left untouched (atomic rollback).

JSON Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to
``/`` and ``~0`` to ``~`` (in that order) and rejects any other use of ``~``.
Array indices must be ``0`` or a decimal number without leading zeros; ``-``
(one past the last element) is accepted only as the target of ``add``.

Every failure raises :class:`JsonPatchError`.  Only the Python standard
library is used.
"""

import copy
import re
from typing import Any, Dict, List, Tuple

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")

_REQUIRED_MEMBERS: Dict[str, Tuple[str, ...]] = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised for invalid pointers, invalid operations or failed patches."""


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"JSON Pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"JSON Pointer {pointer!r} must be empty or start with '/'")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE_RE.search(token):
            raise JsonPatchError(f"JSON Pointer {pointer!r} contains an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` references inside ``document``."""
    return _get(document, parse_pointer(pointer))


def apply_patch(document: Any, patch: List[Dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Either every operation succeeds or :class:`JsonPatchError` is raised and
    ``document`` is left exactly as it was.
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
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} requires member {member!r}")

    path = parse_pointer(operation["path"])
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_get(document, path), operation["value"]):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(operation["from"])
    if op == "copy":
        return _add(document, path, copy.deepcopy(_get(document, source)))
    if source == path:
        _get(document, source)
        return document
    if path[: len(source)] == source:
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    return _add(document, path, _remove(document, source))


def _parse_index(token: str, length: int, *, allow_end: bool) -> int:
    if allow_end and token == "-":
        return length
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} is out of range")
    return index


def _get(document: Any, tokens: List[str]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"member {token!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_parse_index(token, len(current), allow_end=False)]
        else:
            raise JsonPatchError(f"cannot traverse into {type(current).__name__} at {token!r}")
    return current


def _parent(document: Any, tokens: List[str]) -> Any:
    parent = _get(document, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {tokens[-1]!r} is not a container")
    return parent


def _add(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _parent(document, tokens), tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    else:
        parent.insert(_parse_index(key, len(parent), allow_end=True), value)
    return document


def _remove(document: Any, tokens: List[str]) -> Any:
    """Remove the referenced value in place and return it."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent, key = _parent(document, tokens), tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        return parent.pop(key)
    return parent.pop(_parse_index(key, len(parent), allow_end=False))


def _replace(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _parent(document, tokens), tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        parent[key] = value
    else:
        parent[_parse_index(key, len(parent), allow_end=False)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values; unlike ``==``, booleans never equal numbers."""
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
