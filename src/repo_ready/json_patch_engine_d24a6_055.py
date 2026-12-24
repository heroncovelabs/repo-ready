"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

A JSON document is made of ``dict`` (object), ``list`` (array) and scalar
values.  :func:`apply_patch` applies a list of patch operations and returns
the patched document; the caller's document is never mutated.

Atomicity
---------
Operations are applied to a deep copy of the input.  If any operation is
malformed or fails (including a ``test`` operation whose value does not
match), :class:`JsonPatchError` is raised and the working copy is discarded,
so no partial result is ever observable.

JSON Pointer
------------
A pointer is either ``""`` (the whole document) or a sequence of ``/``
prefixed reference tokens.  Within a token ``~1`` decodes to ``/`` and ``~0``
to ``~``; any other ``~`` sequence is rejected.  Array indices must be ``0``
or a decimal number without leading zeros, and must lie within the array.
The ``-`` token (one past the last element) is only accepted as the target of
``add``.

Only the Python standard library is used.
"""

import copy
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        tokens.append(_unescape_token(raw, pointer))
    return tokens


def _unescape_token(raw: str, pointer: str) -> str:
    parts = raw.split("~")
    for part in parts[1:]:
        if not part or part[0] not in "01":
            raise JsonPointerError(f"invalid '~' escape in pointer {pointer!r}")
    # Decode ~1 before ~0 so that "~01" yields "~1" rather than "/".
    return raw.replace("~1", "/").replace("~0", "~")


def _array_index(container: list, token: str, *, allow_end: bool) -> int:
    """Convert ``token`` to a valid index into ``container``."""
    size = len(container)
    if token == "-":
        if allow_end:
            return size
        raise JsonPointerError("'-' array index is only valid as an add target")
    if not token.isdecimal() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = size if allow_end else size - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range for length {size}")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into {type(container).__name__} with {token!r}")


def _walk(document: Any, tokens: list[str]) -> Any:
    node = document
    for token in tokens:
        node = _child(node, token)
    return node


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``document`` without mutating it."""
    return _walk(document, parse_pointer(pointer))


def _parent(document: Any, tokens: list[str]) -> tuple[Any, str]:
    """Return the container holding the target of ``tokens`` and the last token."""
    try:
        parent = _walk(document, tokens[:-1])
    except JsonPointerError as exc:
        raise JsonPointerError(f"parent does not exist: {exc}") from exc
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent is a {type(parent).__name__}, not a container")
    return parent, tokens[-1]


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, token = _parent(document, tokens)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, allow_end=True), value)
    return document


def _remove(document: Any, tokens: list[str]) -> tuple[Any, Any]:
    """Remove the target of ``tokens``; return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPointerError("cannot remove the document root")
    parent, token = _parent(document, tokens)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found")
        return document, parent.pop(token)
    return document, parent.pop(_array_index(parent, token, allow_end=False))


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, token = _parent(document, tokens)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found")
        parent[token] = value
    else:
        parent[_array_index(parent, token, allow_end=False)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, distinguishing booleans from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right


def _member(operation: dict, name: str, index: int) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation {index}: missing {name!r}")
    return operation[name]


def _apply_operation(document: Any, operation: Any, index: int) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {index}: must be an object")
    op = _member(operation, "op", index)
    if not isinstance(op, str) or op not in _OPERATIONS:
        raise JsonPatchError(f"operation {index}: unknown op {op!r}")
    tokens = parse_pointer(_member(operation, "path", index))

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_member(operation, "value", index)))
    if op == "remove":
        return _remove(document, tokens)[0]
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(_member(operation, "value", index)))
    if op == "test":
        expected = _member(operation, "value", index)
        if not _json_equal(_walk(document, tokens), expected):
            raise JsonPatchError(f"operation {index}: test failed at {operation['path']!r}")
        return document

    from_tokens = parse_pointer(_member(operation, "from", index))
    if op == "copy":
        return _add(document, tokens, copy.deepcopy(_walk(document, from_tokens)))
    # move
    if len(tokens) > len(from_tokens) and tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"operation {index}: cannot move a value into its own descendant")
    if tokens == from_tokens:
        _walk(document, from_tokens)
        return document
    document, value = _remove(document, from_tokens)
    return _add(document, tokens, value)


def apply_patch(document: Any, patch: list) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` (or its subclass :class:`JsonPointerError`)
    if any operation fails; ``document`` is left unchanged in every case.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation, index)
        except JsonPointerError as exc:
            raise JsonPointerError(f"operation {index}: {exc}") from exc
    return working
