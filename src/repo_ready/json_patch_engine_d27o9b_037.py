"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  Application is atomic: operations run against a deep
copy, so if any operation fails a :class:`JsonPatchError` is raised and the
caller's document is left exactly as it was.  Values taken from the patch are
copied too, so the result never aliases the patch.

JSON Pointers are parsed by :func:`parse_pointer`.  ``~1`` decodes to ``/``
and ``~0`` to ``~``; any other ``~`` sequence is rejected.  Array indices must
be ``0`` or a decimal number without leading zeros, and ``-`` (the position
after the last element) is only accepted as the target of ``add``.

The ``test`` operation compares values with JSON semantics: numbers compare
numerically, but booleans are never equal to numbers.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any, List, Mapping, Sequence, Tuple

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a pointer is malformed or a patch operation fails."""


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(array: list, token: str, pointer: str, *, allow_end: bool) -> int:
    """Return the index ``token`` names in ``array``, validating its bounds."""
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError(f"pointer {pointer!r}: '-' is only valid for add")
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"pointer {pointer!r}: invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"pointer {pointer!r}: array index {index} out of range")
    return index


def _get(document: Any, tokens: Sequence[str], pointer: str) -> Any:
    """Return the value at ``tokens``, raising if any step is missing."""
    node = document
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchError(f"pointer {pointer!r}: member {token!r} not found")
            node = node[token]
        elif isinstance(node, list):
            node = node[_array_index(node, token, pointer, allow_end=False)]
        else:
            raise JsonPatchError(f"pointer {pointer!r}: cannot traverse into a scalar")
    return node


def _parent(document: Any, tokens: Sequence[str], pointer: str) -> Tuple[Any, str]:
    """Return the container holding the target of ``tokens`` and its last token."""
    parent = _get(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"pointer {pointer!r}: parent is not an object or array")
    return parent, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent, key = _parent(document, tokens, pointer)
    if isinstance(parent, list):
        parent.insert(_array_index(parent, key, pointer, allow_end=True), value)
    else:
        parent[key] = value
    return document


def _remove(document: Any, pointer: str) -> Tuple[Any, Any]:
    """Remove the value at ``pointer``; return the document and removed value."""
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent, key = _parent(document, tokens, pointer)
    if isinstance(parent, list):
        removed = parent.pop(_array_index(parent, key, pointer, allow_end=False))
    else:
        if key not in parent:
            raise JsonPatchError(f"pointer {pointer!r}: member {key!r} not found")
        removed = parent.pop(key)
    return document, removed


def _replace(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent, key = _parent(document, tokens, pointer)
    if isinstance(parent, list):
        parent[_array_index(parent, key, pointer, allow_end=False)] = value
    else:
        if key not in parent:
            raise JsonPatchError(f"pointer {pointer!r}: member {key!r} not found")
        parent[key] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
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


def _member(operation: Mapping[str, Any], name: str, position: int) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation {position}: missing {name!r} member")
    return operation[name]


def _apply_operation(document: Any, operation: Any, position: int) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError(f"operation {position}: must be an object")
    op = _member(operation, "op", position)
    if op not in _OPERATIONS:
        raise JsonPatchError(f"operation {position}: unknown op {op!r}")
    path = _member(operation, "path", position)

    if op == "add":
        value = copy.deepcopy(_member(operation, "value", position))
        return _add(document, path, value)
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        value = copy.deepcopy(_member(operation, "value", position))
        return _replace(document, path, value)
    if op == "test":
        expected = _member(operation, "value", position)
        actual = _get(document, parse_pointer(path), path)
        if not _json_equal(actual, expected):
            raise JsonPatchError(f"operation {position}: test failed at {path!r}")
        return document

    source = _member(operation, "from", position)
    parse_pointer(path)
    if op == "copy":
        value = copy.deepcopy(_get(document, parse_pointer(source), source))
        return _add(document, path, value)
    if path == source:
        _get(document, parse_pointer(source), source)
        return document
    if path.startswith(source + "/"):
        raise JsonPatchError(
            f"operation {position}: cannot move {source!r} into its own descendant {path!r}"
        )
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: Sequence[Any]) -> Any:
    """Return ``document`` with ``patch`` applied, leaving the input unchanged.

    Raises :class:`JsonPatchError` if the patch is malformed or any operation
    fails; in that case no partial result is produced.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        result = _apply_operation(result, operation, position)
    return result
