"""Apply RFC 6902 JSON Patch documents addressed by RFC 6901 JSON Pointers.

:func:`apply_patch` applies every operation (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a deep copy of the input
document.  The patch is atomic: if any operation fails, a
:class:`JsonPatchError` is raised and nothing is returned, so the caller's
document is never mutated and no partially patched result escapes.

Pointers are validated strictly.  A non-empty pointer must start with ``/``;
``~`` must be followed by ``0`` or ``1``; ``~1`` decodes to ``/`` and ``~0``
to ``~``.  Array indices must be ``0`` or a decimal without leading zeros,
and the ``-`` index (one past the end) is only accepted as an ``add`` target.

``test`` compares values with JSON semantics, so ``true`` is not equal to
``1`` and ``1`` equals ``1.0``.

Only the Python standard library is used.
"""

import copy
import re

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised for a malformed patch, an invalid pointer or a failed operation."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    if re.search(r"~(?![01])", pointer):
        raise JsonPatchError(f"invalid '~' escape in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def _array_index(container: list, token: str, *, allow_end: bool) -> int:
    """Return the list index named by ``token``; ``allow_end`` admits ``len``."""
    if token == "-" and allow_end:
        return len(container)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _child(node, token: str):
    """Return the member or element of ``node`` named by ``token``."""
    if isinstance(node, dict):
        if token not in node:
            raise JsonPatchError(f"member {token!r} not found")
        return node[token]
    if isinstance(node, list):
        return node[_array_index(node, token, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into {type(node).__name__} with token {token!r}")


def _walk(document, tokens: list[str]):
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document, pointer: str):
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left, right) -> bool:
    """Compare two JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right


def _add(document, tokens: list[str], value):
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, token, allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add to {type(parent).__name__}")
    return document


def _remove(document, tokens: list[str]):
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found")
        return document, parent.pop(token)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(parent, token, allow_end=False))
    raise JsonPatchError(f"cannot remove from {type(parent).__name__}")


def _replace(document, tokens: list[str], value):
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found")
        parent[token] = value
    elif isinstance(parent, list):
        parent[_array_index(parent, token, allow_end=False)] = value
    else:
        raise JsonPatchError(f"cannot replace in {type(parent).__name__}")
    return document


def _validate_operation(operation, position: int) -> str:
    """Check the shape of one operation object and return its ``op`` name."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {position} must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"operation {position} has unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"operation {position} ({op}) is missing {member!r}")
    return op


def _apply_operation(document, operation: dict, op: str):
    tokens = parse_pointer(operation["path"])
    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, tokens)[0]
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_walk(document, tokens), operation["value"]):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    source = parse_pointer(operation["from"])
    if op == "copy":
        return _add(document, tokens, copy.deepcopy(_walk(document, source)))
    # move
    if tokens[: len(source)] == source and len(tokens) > len(source):
        raise JsonPatchError(f"cannot move {operation['from']!r} into its own descendant")
    if tokens == source:
        _walk(document, source)
        return document
    document, value = _remove(document, source)
    return _add(document, tokens, value)


def apply_patch(document, patch: list):
    """Apply ``patch`` atomically and return the patched copy of ``document``.

    Args:
        document: Any JSON-compatible value; it is never modified.
        patch: A list of RFC 6902 operation objects.

    Raises:
        JsonPatchError: When the patch is malformed or any operation fails.
            The caller's document is left untouched in every case.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        op = _validate_operation(operation, position)
        try:
            result = _apply_operation(result, operation, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position} ({op}) failed: {exc}") from None
    return result
