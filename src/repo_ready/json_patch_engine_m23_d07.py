"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` takes a JSON document (dicts, lists and scalars as
produced by :func:`json.loads`) and a list of operation objects, and returns
the patched document.  All six operations are supported: ``add``,
``remove``, ``replace``, ``move``, ``copy`` and ``test``.

Application is atomic: the operations run against a deep copy of the
document, so if any operation fails a :class:`JsonPatchError` is raised and
none of the earlier operations are visible.  The caller's document and patch
are never mutated, and values taken from the patch are copied before they are
inserted.

JSON Pointers are parsed strictly: a non-empty pointer must start with
``/``, ``~0`` decodes to ``~`` and ``~1`` decodes to ``/``, and any other use
of ``~`` is rejected.  Array indices must be ``0`` or a decimal number without
leading zeros; ``-`` (the position past the last element) is only accepted as
the target of ``add`` (and therefore of ``move`` and ``copy``).

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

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
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def _array_index(container: list, token: str, pointer: str, *, allow_end: bool) -> int:
    """Return the list index named by ``token``, validating its range."""
    if token == "-" and allow_end:
        return len(container)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def _child(node: Any, token: str, pointer: str) -> Any:
    """Return the existing child of ``node`` named by ``token``."""
    if isinstance(node, dict):
        if token not in node:
            raise JsonPatchError(f"member {token!r} not found for pointer {pointer!r}")
        return node[token]
    if isinstance(node, list):
        return node[_array_index(node, token, pointer, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into a scalar for pointer {pointer!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    node = document
    for token in parse_pointer(pointer):
        node = _child(node, token, pointer)
    return node


def _parent(document: Any, pointer: str) -> tuple[Any, str]:
    """Return the container holding the target of ``pointer`` and its last token."""
    tokens = parse_pointer(pointer)
    node = document
    for token in tokens[:-1]:
        node = _child(node, token, pointer)
    if not isinstance(node, (dict, list)):
        raise JsonPatchError(f"parent of pointer {pointer!r} is not a container")
    return node, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    return document


def _remove(document: Any, pointer: str) -> tuple[Any, Any]:
    """Remove the target of ``pointer``; return the document and removed value."""
    if pointer == "":
        raise JsonPatchError("cannot remove the document root")
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found for pointer {pointer!r}")
        return document, parent.pop(token)
    return document, parent.pop(_array_index(parent, token, pointer, allow_end=False))


def _replace(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found for pointer {pointer!r}")
        parent[token] = value
    else:
        parent[_array_index(parent, token, pointer, allow_end=False)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    numbers = (int, float)
    if isinstance(left, numbers) and isinstance(right, numbers):
        return left == right
    return type(left) is type(right) and left == right


def _validate_operation(operation: Any, position: int) -> str:
    """Check the shape of one operation object and return its ``op`` name."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {position} must be an object")
    op = operation.get("op")
    if not isinstance(op, str) or op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"operation {position} has unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"operation {position} ({op}) is missing {member!r}")
    return op


def _apply_operation(document: Any, operation: dict, op: str) -> Any:
    path = operation["path"]
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(resolve_pointer(document, path), operation["value"]):
            raise JsonPatchError(f"test failed at pointer {path!r}")
        return document
    source = operation["from"]
    if op == "copy":
        return _add(document, path, copy.deepcopy(resolve_pointer(document, source)))
    from_tokens, path_tokens = parse_pointer(source), parse_pointer(path)
    if from_tokens == path_tokens:
        resolve_pointer(document, source)
        return document
    if path_tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list) -> Any:
    """Return ``document`` with every operation in ``patch`` applied.

    Raises :class:`JsonPatchError` if any operation is malformed or fails, in
    which case no change from the patch is kept.  ``document`` itself is
    never modified.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        op = _validate_operation(operation, position)
        working = _apply_operation(working, operation, op)
    return working
