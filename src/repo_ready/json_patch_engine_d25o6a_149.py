"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON-compatible value built
from dicts, lists, strings, numbers, booleans and ``None``.

Patching is atomic: operations run against a deep copy of the input, so the
caller's document is never mutated and, when any operation fails, the whole
patch is rolled back by discarding the working copy and raising
:class:`JsonPatchError`.  Values taken from the patch are copied too, so the
result never aliases objects owned by the patch.

JSON Pointers are validated strictly: a non-empty pointer must start with
``/``, ``~`` may only appear as ``~0`` (``~``) or ``~1`` (``/``), array
indices must be ``0`` or a decimal without leading zeros, and ``-`` (the
position past the last element) is only accepted as the target of ``add``.

Only the Python standard library is used.
"""

import copy
import re

__all__ = ["JsonPatchError", "JsonPointerError", "apply_patch", "parse_pointer", "resolve_pointer"]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE = re.compile(r"~(?![01])")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or an operation cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    ``""`` refers to the whole document and yields ``[]``.  ``~1`` is decoded
    before ``~0`` so that ``~01`` becomes ``~1`` rather than ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    if _BAD_ESCAPE.search(pointer):
        raise JsonPointerError(f"invalid '~' escape in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def _array_index(container: list, token: str, *, allow_end: bool) -> int:
    """Return the list index named by ``token``.

    With ``allow_end`` (insertion), ``-`` and ``len(container)`` are valid and
    mean "append"; otherwise the index must name an existing element.
    """
    if token == "-" and allow_end:
        return len(container)
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range for length {len(container)}")
    return index


def _child(container, token: str):
    """Return the member of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into {type(container).__name__} with token {token!r}")


def _walk(document, tokens: list[str]):
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document, pointer: str):
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left, right) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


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
        raise JsonPointerError(f"parent of {token!r} is a {type(parent).__name__}, not a container")
    return document


def _remove(document, tokens: list[str]):
    """Remove the value at ``tokens`` and return it."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found")
        return parent.pop(token)
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, token, allow_end=False))
    raise JsonPointerError(f"parent of {token!r} is a {type(parent).__name__}, not a container")


def _replace(document, tokens: list[str], value):
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    _child(parent, token)
    if isinstance(parent, list):
        parent[int(token)] = value
    else:
        parent[token] = value
    return document


def _member(operation: dict, name: str):
    if name not in operation:
        raise JsonPatchError(f"operation {operation.get('op')!r} requires {name!r}")
    return operation[name]


def _apply_operation(document, operation):
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = _member(operation, "op")
    tokens = parse_pointer(_member(operation, "path"))

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_member(operation, "value")))
    if op == "remove":
        _remove(document, tokens)
        return document
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(_member(operation, "value")))
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(_walk(document, tokens), expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    if op in ("move", "copy"):
        from_tokens = parse_pointer(_member(operation, "from"))
        if op == "copy":
            return _add(document, tokens, copy.deepcopy(_walk(document, from_tokens)))
        if from_tokens == tokens:
            _walk(document, from_tokens)
            return document
        if tokens[: len(from_tokens)] == from_tokens:
            raise JsonPatchError(f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}")
        return _add(document, tokens, _remove(document, from_tokens))
    raise JsonPatchError(f"unknown operation {op!r}")


def apply_patch(document, patch: list):
    """Apply the RFC 6902 ``patch`` to ``document`` and return the result.

    Args:
        document: JSON-compatible value; it is never modified.
        patch: List of operation objects, each with ``op`` and ``path`` plus
            ``value`` (``add``, ``replace``, ``test``) or ``from``
            (``move``, ``copy``).

    Returns:
        The patched document as a new value.

    Raises:
        JsonPatchError: When the patch is malformed or any operation fails
            (including a failed ``test``).  The message names the zero-based
            index of the failing operation and no partial result is exposed.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return working
