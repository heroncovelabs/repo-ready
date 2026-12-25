"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document made of
dicts, lists and scalars.  The patch is atomic: every operation runs against
a private deep copy of the document, so when any operation fails a
:class:`JsonPatchError` is raised and the caller's document is left exactly
as it was.  On success the patched copy is returned; the input is never
mutated.

JSON Pointers are parsed by :func:`parse_pointer`.  ``""`` addresses the
whole document; any other pointer must start with ``/``.  Reference tokens
are unescaped with ``~1`` becoming ``/`` and then ``~0`` becoming ``~``; a
``~`` followed by anything else is rejected.  Array indices must be ``0`` or
a decimal number without leading zeros.  ``-`` (the slot past the last
element) is only accepted as the target of ``add``.

Only the Python standard library is used.
"""

import copy
import re

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer"]

_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_BAD_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch is invalid or an operation fails."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE.search(raw):
            raise JsonPatchError(f"pointer {pointer!r} contains an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, array: list, *, allow_end: bool) -> int:
    """Return the list index named by ``token``, validating its syntax and range.

    With ``allow_end`` the index may equal ``len(array)`` (``-`` or an
    explicit number), which is where ``add`` inserts at the end.
    """
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError("array index '-' is only valid for 'add'")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} is out of range for length {len(array)}")
    return index


def _child(container, token: str):
    """Return the value under ``token`` in a dict or list."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into {type(container).__name__} with token {token!r}")


def _resolve(document, tokens: list[str]):
    """Return the value addressed by ``tokens``."""
    value = document
    for token in tokens:
        value = _child(value, token)
    return value


def _parent(document, tokens: list[str]):
    """Return ``(container, last_token)`` for a non-root pointer."""
    container = _resolve(document, tokens[:-1])
    if not isinstance(container, (dict, list)):
        raise JsonPatchError(f"parent of {tokens[-1]!r} is a {type(container).__name__}, not a container")
    return container, tokens[-1]


def _add(document, tokens: list[str], value):
    if not tokens:
        return value
    container, token = _parent(document, tokens)
    if isinstance(container, dict):
        container[token] = value
    else:
        container.insert(_array_index(token, container, allow_end=True), value)
    return document


def _remove(document, tokens: list[str]):
    """Remove the addressed value and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    container, token = _parent(document, tokens)
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return document, container.pop(token)
    return document, container.pop(_array_index(token, container, allow_end=False))


def _replace(document, tokens: list[str], value):
    if not tokens:
        return value
    container, token = _parent(document, tokens)
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        container[token] = value
    else:
        container[_array_index(token, container, allow_end=False)] = value
    return document


def _json_equal(left, right) -> bool:
    """Compare values with JSON semantics (``true`` is not the number ``1``)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right


def _member(operation: dict, name: str, index: int):
    if name not in operation:
        raise JsonPatchError(f"operation {index} is missing {name!r}")
    return operation[name]


def _apply_operation(document, operation, index: int):
    """Apply one operation to ``document`` (which it may mutate) and return the result."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    op = _member(operation, "op", index)
    if op not in _OPERATIONS:
        raise JsonPatchError(f"operation {index} has unknown op {op!r}")
    path = parse_pointer(_member(operation, "path", index))

    if op == "add":
        return _add(document, path, copy.deepcopy(_member(operation, "value", index)))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(_member(operation, "value", index)))
    if op == "test":
        expected = _member(operation, "value", index)
        if not _json_equal(_resolve(document, path), expected):
            raise JsonPatchError(f"operation {index}: test failed at {operation['path']!r}")
        return document

    source = parse_pointer(_member(operation, "from", index))
    if op == "copy":
        return _add(document, path, copy.deepcopy(_resolve(document, source)))
    if path == source:
        _resolve(document, source)
        return document
    if path[: len(source)] == source:
        raise JsonPatchError(f"operation {index}: cannot move {operation['from']!r} into its own descendant")
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document, patch: list):
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    Raises :class:`JsonPatchError` if the patch is malformed or any operation
    fails; in that case no change is visible because the caller's
    ``document`` is never modified.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        working = _apply_operation(working, operation, index)
    return working
