"""Apply RFC 6902 JSON Patch documents addressed by RFC 6901 JSON Pointers.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON-like document built
from dicts, lists and scalars.  The caller's document is never mutated: the
patch runs against a deep copy, and the copy is only returned once every
operation has succeeded.  Any failure raises :class:`JsonPatchError` and
discards the partial result, so a patch is applied atomically or not at all.

Pointers follow RFC 6901: ``""`` is the whole document, every other pointer
starts with ``/`` and its reference tokens are unescaped by turning ``~1``
into ``/`` and then ``~0`` into ``~``.  Any other ``~`` sequence is invalid.
Array indices must be ``0`` or a decimal number without leading zeros; the
``-`` token (past the last element) is accepted only as an ``add`` target.

The ``test`` operation compares values with JSON semantics: numbers are
equal when mathematically equal, but booleans never equal numbers.

Only the Python standard library is used.
"""

import copy

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_VALUE_OPS = frozenset({"add", "replace", "test"})
_FROM_OPS = frozenset({"move", "copy"})


class JsonPatchError(ValueError):
    """Raised when a pointer or patch is invalid or cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if "~" in raw.replace("~0", "").replace("~1", ""):
            raise JsonPatchError(f"invalid escape in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(container: list, token: str, *, allow_end: bool) -> int:
    """Return the list index named by ``token``, validating its range."""
    if token == "-":
        if allow_end:
            return len(container)
        raise JsonPatchError("'-' index is only valid as an add target")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _child(node, token: str):
    """Return the member of ``node`` named by ``token``."""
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
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _add(document, tokens: list[str], value):
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, key, allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add to {type(parent).__name__}")
    return document


def _remove(document, tokens: list[str]):
    """Remove the value at ``tokens`` and return it."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} not found")
        return parent.pop(key)
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, key, allow_end=False))
    raise JsonPatchError(f"cannot remove from {type(parent).__name__}")


def _replace(document, tokens: list[str], value):
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} not found")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_array_index(parent, key, allow_end=False)] = value
    else:
        raise JsonPatchError(f"cannot replace in {type(parent).__name__}")
    return document


def _member(operation: dict, name: str):
    if name not in operation:
        raise JsonPatchError(f"operation {operation.get('op')!r} requires {name!r}")
    return operation[name]


def _apply_operation(document, operation):
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = _member(operation, "op")
    if not isinstance(op, str):
        raise JsonPatchError(f"op must be a string, got {type(op).__name__}")
    tokens = parse_pointer(_member(operation, "path"))
    if op in _VALUE_OPS:
        value = _member(operation, "value")
    elif op in _FROM_OPS:
        from_tokens = parse_pointer(_member(operation, "from"))

    if op == "add":
        return _add(document, tokens, copy.deepcopy(value))
    if op == "remove":
        _remove(document, tokens)
        return document
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(value))
    if op == "test":
        if not _json_equal(_walk(document, tokens), value):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    if op == "copy":
        return _add(document, tokens, copy.deepcopy(_walk(document, from_tokens)))
    if op == "move":
        if from_tokens == tokens:
            _walk(document, from_tokens)
            return document
        if tokens[: len(from_tokens)] == from_tokens:
            raise JsonPatchError("cannot move a value into its own descendant")
        return _add(document, tokens, _remove(document, from_tokens))
    raise JsonPatchError(f"unknown operation {op!r}")


def apply_patch(document, patch: list):
    """Apply ``patch`` to ``document`` and return the patched copy.

    Args:
        document: JSON-like value (dicts, lists, strings, numbers, booleans
            and ``None``).  It is never modified.
        patch: List of RFC 6902 operation objects.

    Returns:
        A new document with every operation applied in order.

    Raises:
        JsonPatchError: When the patch is malformed, a pointer is invalid or
            unresolvable, or a ``test`` operation fails.  No partial result is
            exposed: the caller's document is left exactly as it was.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return result
