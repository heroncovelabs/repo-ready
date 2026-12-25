"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a deep copy of the input
document and returns the result.  The caller's document is never mutated, so
a patch is atomic: if any operation fails, :class:`JsonPatchError` is raised
and every change made by earlier operations is discarded.

Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to ``/``
and ``~0`` to ``~`` and rejects any other use of ``~``.  Array indices must be
``0`` or a decimal number without leading zeros; ``-`` (one past the last
element) is only accepted as an ``add`` target.  Missing parents, out of range
indices and moving a location into one of its own descendants are errors.

Only the Python standard library is used.
"""

import copy
from typing import Any, Dict, List, Tuple, Union

Container = Union[Dict[str, Any], List[Any]]

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]


class JsonPatchError(ValueError):
    """Raised when a pointer or patch is invalid or an operation fails."""


def parse_pointer(pointer: str) -> List[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    The empty string refers to the whole document and yields ``[]``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        tokens.append(_unescape(raw, pointer))
    return tokens


def _unescape(token: str, pointer: str) -> str:
    parts = token.split("~")
    for part in parts[1:]:
        if not part or part[0] not in "01":
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    # Order matters: "~01" must become "~1", not "/".
    return token.replace("~1", "/").replace("~0", "~")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"pointer {pointer!r}: member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_index(container, token, pointer, allow_end=False)]
    raise JsonPatchError(f"pointer {pointer!r}: cannot traverse into a scalar")


def _index(array: List[Any], token: str, pointer: str, allow_end: bool) -> int:
    """Convert ``token`` to a valid index into ``array``.

    With ``allow_end`` the index may equal ``len(array)`` (``-`` included),
    which is where ``add`` inserts.
    """
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError(f"pointer {pointer!r}: '-' does not refer to an element")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"pointer {pointer!r}: invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"pointer {pointer!r}: array index {index} out of range")
    return index


def _parent(document: Any, pointer: str) -> Tuple[Container, str]:
    """Return the container holding the target of ``pointer`` and its key."""
    tokens = parse_pointer(pointer)
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"pointer {pointer!r}: parent is not a container")
    return parent, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_index(parent, token, pointer, allow_end=True), value)
    return document


def _remove(document: Any, pointer: str) -> Tuple[Any, Any]:
    """Remove the target of ``pointer``; return the document and removed value."""
    if pointer == "":
        raise JsonPatchError("cannot remove the document root")
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"pointer {pointer!r}: member {token!r} not found")
        return document, parent.pop(token)
    return document, parent.pop(_index(parent, token, pointer, allow_end=False))


def _replace(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"pointer {pointer!r}: member {token!r} not found")
        parent[token] = value
    else:
        parent[_index(parent, token, pointer, allow_end=False)] = value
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
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


_REQUIRED = {
    "add": ("value",),
    "remove": (),
    "replace": ("value",),
    "move": ("from",),
    "copy": ("from",),
    "test": ("value",),
}


def _validate(operation: Any, position: int) -> None:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {position} must be an object")
    op = operation.get("op")
    if op not in _REQUIRED:
        raise JsonPatchError(f"operation {position} has unknown op {op!r}")
    if not isinstance(operation.get("path"), str):
        raise JsonPatchError(f"operation {position} ({op}) needs a string 'path'")
    for member in _REQUIRED[op]:
        if member not in operation:
            raise JsonPatchError(f"operation {position} ({op}) needs {member!r}")
    if "from" in _REQUIRED[op] and not isinstance(operation["from"], str):
        raise JsonPatchError(f"operation {position} ({op}) needs a string 'from'")


def _apply_one(document: Any, operation: Dict[str, Any]) -> Any:
    op = operation["op"]
    path = operation["path"]
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(resolve_pointer(document, path), operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    source = operation["from"]
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, source))
        return _add(document, path, value)
    # move
    if path == source:
        resolve_pointer(document, source)
        return document
    if path.startswith(source + "/"):
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: List[Dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    The operation is all-or-nothing: on any failure :class:`JsonPatchError`
    is raised and ``document`` is left exactly as it was.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    for position, operation in enumerate(patch):
        _validate(operation, position)
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            working = _apply_one(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position} ({operation['op']}): {exc}") from None
    return working
