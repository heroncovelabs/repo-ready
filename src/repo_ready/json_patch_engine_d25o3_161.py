"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` runs every operation (``add``, ``remove``, ``replace``,
``move``, ``copy`` and ``test``) against a deep copy of the target document.
A patch is atomic: if any operation fails, :class:`JsonPatchError` is raised
and the working copy is discarded, so the caller's document is never mutated
and no partial result escapes.

Pointers are parsed by :func:`parse_pointer`: ``""`` addresses the whole
document, every other pointer starts with ``/`` and its reference tokens are
unescaped (``~1`` to ``/`` and then ``~0`` to ``~``).  A ``~`` followed by
anything other than ``0`` or ``1`` is rejected.

Array indices must be ``0`` or a decimal number without leading zeros that
lies within the array; ``add`` may also target one past the end, or ``-``,
to append.  Parents must already exist, and ``move`` cannot relocate a value
into one of its own descendants.

Only the Python standard library is used.
"""

import copy

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_MISSING = object()


class JsonPatchError(ValueError):
    """Raised when a pointer or patch is invalid or an operation fails."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for token in pointer[1:].split("/"):
        stripped = token.replace("~0", "").replace("~1", "")
        if "~" in stripped:
            raise JsonPatchError(f"invalid escape sequence in pointer: {pointer!r}")
        tokens.append(token.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(array: list, token: str, *, allow_end: bool) -> int:
    """Convert ``token`` to an index into ``array``, validating its range."""
    limit = len(array) if allow_end else len(array) - 1
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError("index '-' is only valid for add")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index: {token!r}")
    index = int(token)
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _child(container, token: str):
    """Return the member of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into {type(container).__name__} with {token!r}")


def resolve_pointer(document, pointer: str):
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token)
    return value


def _parent(document, tokens: list[str]):
    """Return the container holding the value addressed by ``tokens``."""
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {tokens[-1]!r} is not a container")
    return parent


def _add(document, tokens: list[str], value):
    if not tokens:
        return value
    parent = _parent(document, tokens)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_array_index(parent, tokens[-1], allow_end=True), value)
    return document


def _remove(document, tokens: list[str]):
    """Remove the value at ``tokens`` and return ``(document, removed)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"member {tokens[-1]!r} not found")
        return document, parent.pop(tokens[-1])
    return document, parent.pop(_array_index(parent, tokens[-1], allow_end=False))


def _replace(document, tokens: list[str], value):
    if not tokens:
        return value
    parent = _parent(document, tokens)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"member {tokens[-1]!r} not found")
        parent[tokens[-1]] = value
    else:
        parent[_array_index(parent, tokens[-1], allow_end=False)] = value
    return document


def _json_equal(left, right) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right


def _member(operation: dict, name: str, index: int):
    value = operation.get(name, _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"operation {index} is missing {name!r}")
    return value


def _apply_operation(document, operation, index: int):
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    op = _member(operation, "op", index)
    tokens = parse_pointer(_member(operation, "path", index))

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_member(operation, "value", index)))
    if op == "remove":
        return _remove(document, tokens)[0]
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(_member(operation, "value", index)))
    if op == "test":
        expected = _member(operation, "value", index)
        if not _json_equal(resolve_pointer(document, operation["path"]), expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    if op in ("move", "copy"):
        source = parse_pointer(_member(operation, "from", index))
        if op == "copy":
            value = copy.deepcopy(resolve_pointer(document, operation["from"]))
            return _add(document, tokens, value)
        if source == tokens:
            resolve_pointer(document, operation["from"])
            return document
        if tokens[: len(source)] == source:
            raise JsonPatchError("cannot move a value into one of its own descendants")
        document, value = _remove(document, source)
        return _add(document, tokens, value)
    raise JsonPatchError(f"operation {index} has unknown op {op!r}")


def apply_patch(document, patch: list):
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises ``JsonPatchError`` if the patch is malformed or any operation
    fails; in that case no changes are visible because ``document`` itself
    is never modified.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        result = _apply_operation(result, operation, index)
    return result
