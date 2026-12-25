"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  Patching is atomic: operations run against a private
deep copy, so if any operation fails a :class:`JsonPatchError` is raised and
neither the caller's document nor the patch is modified.  Values taken from
the patch are copied as well, so the result never aliases the patch.

JSON Pointers are parsed by :func:`parse_pointer`, which rejects pointers that
do not start with ``/`` and invalid ``~`` escapes, and decodes ``~1`` to ``/``
and then ``~0`` to ``~``.  :func:`resolve_pointer` reads a value without
mutating the document.  Array indices must be ``0`` or a decimal number
without a leading zero or sign; ``-`` (past the last element) is only valid
as the target of ``add``.  Missing parents, out-of-range indices and moving a
location into one of its own descendants are rejected.

The ``test`` operation compares values by JSON semantics: ``true`` is not
equal to ``1``, while ``1`` and ``1.0`` are equal.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_REQUIRES_VALUE = ("add", "replace", "test")
_REQUIRES_FROM = ("move", "copy")


class JsonPointerError(ValueError):
    """Raised for a malformed JSON Pointer or one that cannot be resolved."""


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or an operation cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw):
            raise JsonPointerError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, array: list, *, allow_end: bool) -> int:
    """Return the index named by ``token``; ``allow_end`` permits ``len(array)``."""
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPointerError("'-' does not refer to an existing array element")
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into a scalar with token {token!r}")


def _walk(document: Any, tokens: list[str]) -> Any:
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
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


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(key, parent, allow_end=True), value)
    else:
        raise JsonPointerError(f"cannot add member {key!r} to a scalar")
    return document


def _remove(document: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found")
        return parent.pop(key)
    if isinstance(parent, list):
        return parent.pop(_array_index(key, parent, allow_end=False))
    raise JsonPointerError(f"cannot remove member {key!r} from a scalar")


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    _child(parent, key)
    if isinstance(parent, list):
        parent[int(key)] = value
    else:
        parent[key] = value
    return document


def _validate(operation: Any, position: int) -> str:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {position} must be an object")
    op = operation.get("op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"operation {position} has unknown op {op!r}")
    if not isinstance(operation.get("path"), str):
        raise JsonPatchError(f"operation {position} needs a string 'path'")
    if op in _REQUIRES_VALUE and "value" not in operation:
        raise JsonPatchError(f"operation {position} ({op}) needs a 'value'")
    if op in _REQUIRES_FROM and not isinstance(operation.get("from"), str):
        raise JsonPatchError(f"operation {position} ({op}) needs a string 'from'")
    return op


def _apply_operation(document: Any, operation: dict, op: str) -> Any:
    path = parse_pointer(operation["path"])
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_walk(document, path), operation["value"]):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    source = parse_pointer(operation["from"])
    if op == "copy":
        return _add(document, path, copy.deepcopy(_walk(document, source)))
    if source == path:
        _walk(document, source)
        return document
    if source == path[: len(source)]:
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    return _add(document, path, _remove(document, source))


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Return ``document`` with ``patch`` applied, leaving both inputs untouched.

    The patch is all-or-nothing: if any operation fails, :class:`JsonPatchError`
    is raised and no partial result is exposed.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        op = _validate(operation, position)
        try:
            result = _apply_operation(result, operation, op)
        except JsonPointerError as exc:
            raise JsonPatchError(f"operation {position} ({op}) failed: {exc}") from exc
    return result
