"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` deep-copies the target document and applies every
operation to the copy.  The patch is atomic: if any operation fails, a
:class:`JsonPatchError` is raised and nothing is returned, so the caller's
document is never mutated and no partially patched result escapes.

JSON Pointers
-------------
A pointer is either ``""`` (the whole document) or a sequence of
``/``-prefixed reference tokens.  In each token ``~1`` decodes to ``/`` and
``~0`` decodes to ``~``; any other ``~`` sequence is rejected.  Array tokens
must be ``0`` or a decimal integer without leading zeros; ``-`` (one past the
last element) is accepted only as the target of ``add``, ``move`` or
``copy``.

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` follow
RFC 6902.  The parent of every target location must exist, and ``move``
rejects a ``from`` location that is a proper prefix of ``path``.  ``test``
compares values by JSON semantics, so ``true`` never equals ``1``.

Only the Python standard library is used.
"""

import copy
import re

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_VALUE_OPS = frozenset({"add", "replace", "test"})
_FROM_OPS = frozenset({"move", "copy"})
_OPS = _VALUE_OPS | _FROM_OPS | {"remove"}


class JsonPatchError(ValueError):
    """Raised when a pointer or patch is invalid or an operation fails."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE_RE.search(token):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def _array_index(array: list, token: str, pointer: str, *, allow_end: bool) -> int:
    """Return the list index named by ``token``, validating its range."""
    if token == "-" and allow_end:
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _resolve(document, tokens: list[str], pointer: str):
    """Return the value at ``tokens``, raising if any step is missing."""
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path {pointer!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, pointer, allow_end=False)]
        else:
            raise JsonPatchError(f"path {pointer!r} traverses a non-container value")
    return current


def _parent(document, tokens: list[str], pointer: str):
    """Return ``(container, last_token)`` for a non-root pointer."""
    container = _resolve(document, tokens[:-1], pointer)
    if not isinstance(container, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not an object or array")
    return container, tokens[-1]


def _add(document, tokens: list[str], pointer: str, value):
    if not tokens:
        return value
    container, token = _parent(document, tokens, pointer)
    if isinstance(container, dict):
        container[token] = value
    else:
        container.insert(_array_index(container, token, pointer, allow_end=True), value)
    return document


def _remove(document, tokens: list[str], pointer: str):
    """Remove the value at ``tokens`` and return ``(document, removed)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    container, token = _parent(document, tokens, pointer)
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        return document, container.pop(token)
    return document, container.pop(_array_index(container, token, pointer, allow_end=False))


def _replace(document, tokens: list[str], pointer: str, value):
    if not tokens:
        return value
    container, token = _parent(document, tokens, pointer)
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        container[token] = value
    else:
        container[_array_index(container, token, pointer, allow_end=False)] = value
    return document


def _json_equal(left, right) -> bool:
    """Compare two JSON values without treating booleans as numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _require_pointer(operation: dict, key: str, position: int) -> tuple[str, list[str]]:
    if key not in operation:
        raise JsonPatchError(f"operation {position} is missing {key!r}")
    pointer = operation[key]
    return pointer, parse_pointer(pointer)


def _apply_operation(document, operation, position: int):
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {position} must be an object")
    op = operation.get("op")
    if op not in _OPS:
        raise JsonPatchError(f"operation {position} has unknown op {op!r}")
    path, tokens = _require_pointer(operation, "path", position)
    if op in _VALUE_OPS and "value" not in operation:
        raise JsonPatchError(f"operation {position} ({op}) is missing 'value'")

    if op == "add":
        return _add(document, tokens, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, tokens, path)[0]
    if op == "replace":
        return _replace(document, tokens, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_resolve(document, tokens, path), operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source, from_tokens = _require_pointer(operation, "from", position)
    if op == "copy":
        value = copy.deepcopy(_resolve(document, from_tokens, source))
        return _add(document, tokens, path, value)
    if tokens[: len(from_tokens)] == from_tokens and len(tokens) > len(from_tokens):
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    if tokens == from_tokens:
        _resolve(document, from_tokens, source)
        return document
    document, value = _remove(document, from_tokens, source)
    return _add(document, tokens, path, value)


def apply_patch(document, patch: list):
    """Return a patched deep copy of ``document``; ``document`` is not mutated.

    Args:
        document: Any JSON-compatible value (dicts, lists and scalars).
        patch: A list of RFC 6902 operation objects.

    Raises:
        JsonPatchError: If the patch is malformed, a pointer is invalid, or
            any operation fails.  In that case no operation takes effect.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        result = _apply_operation(result, operation, position)
    return result
