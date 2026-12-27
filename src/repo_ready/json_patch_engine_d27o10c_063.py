"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document built from
dicts, lists and scalars.  The patch is atomic: every operation runs against a
private deep copy, so if any operation fails a :class:`JsonPatchError` is
raised and the caller's document is left exactly as it was.  On success the
patched copy is returned; the input document and patch are never mutated.

Pointers follow RFC 6901: ``""`` is the whole document, every other pointer
starts with ``/`` and each reference token has ``~1`` decoded to ``/`` and
then ``~0`` decoded to ``~``.  Any other ``~`` sequence is rejected.  Array
indices must be ``0`` or a decimal number without leading zeros; ``-`` (the
position after the last element) is accepted only as the target of ``add``.

Only the Python standard library is used.
"""

import copy
import re

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a pointer is malformed or a patch operation cannot apply."""


def parse_pointer(pointer):
    """Split an RFC 6901 pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document, pointer):
    """Return the value ``pointer`` references in ``document`` without copying it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document, patch):
    """Return a patched deep copy of ``document``; raise on any failed operation."""
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return result


def _apply_operation(document, operation):
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} requires a {member!r} member")

    path = operation["path"]
    tokens = parse_pointer(path)
    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        if tokens:
            _remove(document, tokens, path)
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "test":
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = operation["from"]
    source_tokens = parse_pointer(source)
    if op == "move":
        if source_tokens == tokens:
            resolve_pointer(document, source)
            return document
        if tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        value = _remove(document, source_tokens, source)
    else:
        value = copy.deepcopy(resolve_pointer(document, source))
    return _add(document, tokens, value, path)


def _child(container, token, pointer):
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"{pointer!r}: member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer)]
    raise JsonPatchError(f"{pointer!r}: cannot traverse into a scalar at {token!r}")


def _array_index(array, token, pointer, *, allow_end=False):
    if allow_end and token == "-":
        return len(array)
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"{pointer!r}: invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"{pointer!r}: array index {index} out of range")
    return index


def _parent(document, tokens, pointer):
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    return parent


def _add(document, tokens, value, pointer):
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    else:
        raise JsonPatchError(f"{pointer!r}: parent is not an object or array")
    return document


def _remove(document, tokens, pointer):
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"{pointer!r}: member {token!r} not found")
        return parent.pop(token)
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, token, pointer))
    raise JsonPatchError(f"{pointer!r}: parent is not an object or array")


def _json_equal(left, right):
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
