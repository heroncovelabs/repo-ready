"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` takes a JSON document (built from dicts, lists, strings,
numbers, booleans and ``None``) and a list of operation objects, and returns
the patched document.  The caller's document is never mutated: operations run
against a deep copy, so a patch is atomic.  If any operation fails, a
:class:`JsonPatchError` is raised and the partially patched copy is discarded,
leaving the original exactly as it was.

Supported operations are ``add``, ``remove``, ``replace``, ``move``, ``copy``
and ``test``.  The following are rejected:

* pointers that do not start with ``/`` (other than the root pointer ``""``)
  or that contain a ``~`` not followed by ``0`` or ``1``;
* array indices with leading zeros, signs or non-digits, indices out of
  range, and ``-`` anywhere except as the final token of an ``add`` target;
* targets whose parent does not exist or is not a container;
* moving a location into one of its own descendants;
* removing the document root.

``test`` compares values with JSON semantics, so ``1`` equals ``1.0`` but
``true`` does not equal ``1``.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE_RE = re.compile(r"~(?![01])")
_VALUE_OPS = {"add", "replace", "test"}
_FROM_OPS = {"move", "copy"}
_OPS = _VALUE_OPS | _FROM_OPS | {"remove"}


class JsonPatchError(ValueError):
    """Raised when a pointer is invalid or a patch operation cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must start with '/'")
    if _INVALID_ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    # Decode ~1 before ~0 so that "~01" becomes "~1" rather than "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    return _resolve(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return ``document`` with every operation in ``patch`` applied, in order."""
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
    if op not in _OPS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _require(operation, "path")
    tokens = parse_pointer(path)
    if op in _VALUE_OPS:
        value = _require(operation, "value")

    if op == "add":
        return _add(document, tokens, copy.deepcopy(value), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        _resolve(document, tokens, path)
        if not tokens:
            return copy.deepcopy(value)
        _remove(document, tokens, path)
        return _add(document, tokens, copy.deepcopy(value), path)
    if op == "test":
        if not _json_equal(_resolve(document, tokens, path), value):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = _require(operation, "from")
    from_tokens = parse_pointer(source)
    if op == "copy":
        moved = copy.deepcopy(_resolve(document, from_tokens, source))
        return _add(document, tokens, moved, path)
    if from_tokens == tokens:
        _resolve(document, from_tokens, source)
        return document
    if tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    moved = _remove(document, from_tokens, source)
    return _add(document, tokens, moved, path)


def _require(operation: dict[str, Any], member: str) -> Any:
    if member not in operation:
        raise JsonPatchError(f"{operation['op']!r} operation requires {member!r}")
    value = operation[member]
    if member in ("path", "from") and not isinstance(value, str):
        raise JsonPatchError(f"{member!r} must be a string")
    return value


def _resolve(document: Any, tokens: list[str], pointer: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path {pointer!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, pointer)]
        else:
            raise JsonPatchError(f"path {pointer!r} traverses a non-container value")
    return current


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = _resolve(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not an object or array")
    return parent


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool = False) -> int:
    if allow_end and token == "-":
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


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
        return parent.pop(token)
    return parent.pop(_array_index(parent, token, pointer))


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right
