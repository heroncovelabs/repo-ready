"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON-compatible document
made of dicts, lists and scalars.  The caller's document is never mutated:
operations run against a deep copy, and the copy is only returned once every
operation has succeeded.  If any operation fails, a :class:`JsonPatchError`
is raised and all earlier operations of the patch are discarded, so a patch
is applied atomically or not at all.

JSON Pointers are parsed by :func:`parse_pointer`.  A pointer is either the
empty string (the whole document) or a sequence of ``/``-prefixed reference
tokens in which ``~1`` stands for ``/`` and ``~0`` for ``~``.  Any other use
of ``~`` is rejected.  Array indices must be ``0`` or a decimal number
without leading zeros; ``-`` (one past the last element) is only accepted as
the target of ``add``.

Only the Python standard library is used.
"""

import copy
from typing import Any, List, Tuple

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> List[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        tokens.append(_unescape(raw, pointer))
    return tokens


def _unescape(raw: str, pointer: str) -> str:
    parts = raw.split("~")
    for part in parts[1:]:
        if not part or part[0] not in "01":
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    # Replacing ~1 before ~0 would turn "~01" into "/" instead of "~1".
    return raw.replace("~1", "/").replace("~0", "~")


def _array_index(token: str, array: list, pointer: str, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError(f"pointer {pointer!r}: '-' is only valid for add")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"pointer {pointer!r}: invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"pointer {pointer!r}: array index {index} out of range")
    return index


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"pointer {pointer!r}: member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, pointer, allow_end=False)]
    raise JsonPatchError(f"pointer {pointer!r}: cannot traverse into a scalar")


def _walk(doc: Any, tokens: List[str], pointer: str) -> Any:
    node = doc
    for token in tokens:
        node = _child(node, token, pointer)
    return node


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``doc`` without modifying ``doc``."""
    return _walk(doc, parse_pointer(pointer), pointer)


def _parent(doc: Any, pointer: str) -> Tuple[Any, str]:
    tokens = parse_pointer(pointer)
    parent = _walk(doc, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"pointer {pointer!r}: parent is not a container")
    return parent, tokens[-1]


def _add(doc: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _parent(doc, pointer)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(token, parent, pointer, allow_end=True), value)
    return doc


def _remove(doc: Any, pointer: str) -> Tuple[Any, Any]:
    """Remove the value at ``pointer``; return ``(new_doc, removed_value)``."""
    if pointer == "":
        raise JsonPatchError("cannot remove the document root")
    parent, token = _parent(doc, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"pointer {pointer!r}: member {token!r} not found")
        return doc, parent.pop(token)
    return doc, parent.pop(_array_index(token, parent, pointer, allow_end=False))


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _parent(doc, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"pointer {pointer!r}: member {token!r} not found")
        parent[token] = value
    else:
        parent[_array_index(token, parent, pointer, allow_end=False)] = value
    return doc


def _json_equal(left: Any, right: Any) -> bool:
    """Compare per RFC 6902 ``test`` semantics (booleans are not numbers)."""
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


_REQUIRED = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


def _apply_operation(doc: Any, operation: Any, position: int) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {position} must be an object")
    op = operation.get("op")
    if op not in _REQUIRED:
        raise JsonPatchError(f"operation {position}: unknown op {op!r}")
    for member in _REQUIRED[op]:
        if member not in operation:
            raise JsonPatchError(f"operation {position} ({op}): missing {member!r}")
    path = operation["path"]
    parse_pointer(path)

    if op == "add":
        return _add(doc, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(doc, path)[0]
    if op == "replace":
        return _replace(doc, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(resolve_pointer(doc, path), operation["value"]):
            raise JsonPatchError(f"operation {position} (test): value at {path!r} differs")
        return doc

    source = operation["from"]
    source_tokens = parse_pointer(source)
    if op == "copy":
        return _add(doc, path, copy.deepcopy(resolve_pointer(doc, source)))
    # move
    if source == path:
        resolve_pointer(doc, source)
        return doc
    if parse_pointer(path)[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(
            f"operation {position} (move): cannot move {source!r} into its own descendant {path!r}"
        )
    doc, value = _remove(doc, source)
    return _add(doc, path, value)


def apply_patch(doc: Any, patch: List[dict]) -> Any:
    """Apply ``patch`` to a copy of ``doc`` and return the patched document.

    The patch is atomic: if any operation fails, :class:`JsonPatchError` is
    raised and no change is visible.  ``doc`` itself is never modified.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(doc)
    for position, operation in enumerate(patch):
        result = _apply_operation(result, operation, position)
    return result
