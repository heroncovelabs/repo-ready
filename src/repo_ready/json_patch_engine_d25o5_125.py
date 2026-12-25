"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` takes a JSON document (``dict``/``list``/scalars as
produced by :mod:`json`) and a patch (a list of operation objects) and returns
the patched document.  The caller's document is never mutated: every
operation runs against a deep copy, and if any operation fails the working
copy is discarded, so a patch is applied atomically or not at all.

Supported operations are ``add``, ``remove``, ``replace``, ``move``, ``copy``
and ``test``.  Pointers are parsed with :func:`parse_pointer`, which unescapes
``~1`` to ``/`` and ``~0`` to ``~`` and rejects any other ``~`` sequence.
Array indices must be ``0`` or a decimal without leading zeros; ``-`` (the
end of an array) is accepted only as the target of ``add``, ``move`` and
``copy``.  ``test`` compares values with JSON semantics, so ``true`` never
equals ``1``.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any, List, Tuple

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> List[str]:
    """Split ``pointer`` into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE_RE.search(token):
            raise JsonPointerError(f"pointer {pointer!r} has an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def _array_index(array: list, token: str, pointer: str, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"pointer {pointer!r}: invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"pointer {pointer!r}: array index {index} out of range")
    return index


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"pointer {pointer!r}: member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPointerError(f"pointer {pointer!r}: cannot traverse into a scalar")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def _parent(document: Any, pointer: str) -> Tuple[Any, str]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPointerError("the root has no parent")
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"pointer {pointer!r}: parent is not a container")
    return parent, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    return document


def _remove(document: Any, pointer: str) -> Tuple[Any, Any]:
    """Remove the value at ``pointer``; return ``(document, removed_value)``."""
    if pointer == "":
        raise JsonPointerError("cannot remove the document root")
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"pointer {pointer!r}: member {token!r} not found")
        return document, parent.pop(token)
    return document, parent.pop(_array_index(parent, token, pointer, allow_end=False))


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return left == right


def _field(operation: dict, name: str, index: int) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation {index} is missing {name!r}")
    return operation[name]


def _apply_operation(document: Any, operation: Any, index: int) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    op = _field(operation, "op", index)
    path = _field(operation, "path", index)
    parse_pointer(path)

    if op == "add":
        return _add(document, path, copy.deepcopy(_field(operation, "value", index)))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        value = copy.deepcopy(_field(operation, "value", index))
        resolve_pointer(document, path)
        if path == "":
            return value
        document, _ = _remove(document, path)
        return _add(document, path, value)
    if op == "move":
        source = _field(operation, "from", index)
        source_tokens = parse_pointer(source)
        path_tokens = parse_pointer(path)
        if source_tokens == path_tokens:
            resolve_pointer(document, source)
            return document
        if path_tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(
                f"operation {index}: cannot move {source!r} into its own descendant {path!r}"
            )
        document, value = _remove(document, source)
        return _add(document, path, value)
    if op == "copy":
        source = _field(operation, "from", index)
        value = copy.deepcopy(resolve_pointer(document, source))
        return _add(document, path, value)
    if op == "test":
        expected = _field(operation, "value", index)
        if not _json_equal(resolve_pointer(document, path), expected):
            raise JsonPatchError(f"operation {index}: test failed at {path!r}")
        return document
    raise JsonPatchError(f"operation {index}: unknown op {op!r}")


def apply_patch(document: Any, patch: List[dict]) -> Any:
    """Return ``document`` with ``patch`` applied, leaving the input untouched.

    The patch is applied to a deep copy; if any operation raises, the copy is
    discarded and the error propagates, so no partial result is observable.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        working = _apply_operation(working, operation, index)
    return working
