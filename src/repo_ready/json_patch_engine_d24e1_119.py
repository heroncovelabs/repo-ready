"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` applies a sequence of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  Application is atomic: every operation runs against a
private deep copy of the input, so if any operation fails the copy is
discarded, the caller's document is left exactly as it was and a
:class:`JsonPatchError` is raised.  Values taken from the patch are copied as
well, so the result never aliases the caller's patch.

JSON Pointers are parsed by :func:`parse_pointer`, which rejects pointers that
do not start with ``/`` and ``~`` escapes other than ``~0`` (``~``) and ``~1``
(``/``).  Array indices must be ``0`` or a decimal number without leading
zeros; ``-`` (one past the last element) is only accepted as an ``add``
target.  Parents of a target must exist, and ``move`` refuses to move a value
into one of its own descendants.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any, Iterable, List, Mapping

__all__ = [
    "JsonPatchError",
    "JsonPatchTestError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer string is syntactically invalid."""


class JsonPatchTestError(JsonPatchError):
    """Raised when a ``test`` operation finds a different value."""


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    ``""`` refers to the whole document and yields no tokens.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must start with '/'")
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPointerError(f"pointer {pointer!r} has an invalid '~' escape")
    # ~1 must be decoded before ~0 so that "~01" becomes "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``.

    The document is only read, never modified.
    """
    return _resolve(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: Iterable[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to ``document`` and return the patched copy.

    The input document is never mutated; on any failure the partially
    patched working copy is discarded and the error is re-raised.
    """
    if isinstance(patch, (str, bytes, Mapping)):
        raise JsonPatchError("patch must be a sequence of operation objects")
    working = copy.deepcopy(document)
    for operation in patch:
        working = _apply_operation(working, operation)
    return working


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = _member(operation, "op")
    pointer = _member(operation, "path")
    if not isinstance(op, str) or not isinstance(pointer, str):
        raise JsonPatchError("operation 'op' and 'path' must be strings")
    tokens = parse_pointer(pointer)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_member(operation, "value")), pointer)
    if op == "remove":
        _remove(document, tokens, pointer)
        return document
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(_member(operation, "value")), pointer)
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(_resolve(document, tokens, pointer), expected):
            raise JsonPatchTestError(f"test failed at {pointer!r}")
        return document
    if op in ("move", "copy"):
        source = _member(operation, "from")
        if not isinstance(source, str):
            raise JsonPatchError("operation 'from' must be a string")
        source_tokens = parse_pointer(source)
        if op == "copy":
            value = copy.deepcopy(_resolve(document, source_tokens, source))
            return _add(document, tokens, value, pointer)
        if source_tokens == tokens:
            _resolve(document, source_tokens, source)
            return document
        if tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {pointer!r}")
        value = _remove(document, source_tokens, source)
        return _add(document, tokens, value, pointer)
    raise JsonPatchError(f"unknown operation {op!r}")


def _member(operation: Mapping[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation is missing required member {name!r}")
    return operation[name]


def _array_index(token: str, size: int, pointer: str, *, allow_end: bool = False) -> int:
    if allow_end and token == "-":
        return size
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    if index > size or (index == size and not allow_end):
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _resolve(document: Any, tokens: List[str], pointer: str) -> Any:
    node = document
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchError(f"path {pointer!r} does not exist")
            node = node[token]
        elif isinstance(node, list):
            node = node[_array_index(token, len(node), pointer)]
        else:
            raise JsonPatchError(f"path {pointer!r} traverses a non-container value")
    return node


def _parent(document: Any, tokens: List[str], pointer: str) -> Any:
    parent = _resolve(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not an object or array")
    return parent


def _add(document: Any, tokens: List[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    else:
        parent.insert(_array_index(key, len(parent), pointer, allow_end=True), value)
    return document


def _remove(document: Any, tokens: List[str], pointer: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        return parent.pop(key)
    return parent.pop(_array_index(key, len(parent), pointer))


def _replace(document: Any, tokens: List[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        parent[key] = value
    else:
        parent[_array_index(key, len(parent), pointer)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
