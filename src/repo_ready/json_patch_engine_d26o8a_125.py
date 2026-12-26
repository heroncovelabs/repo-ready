"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a deep copy of the target
document and returns the result.  The patch is atomic: if any operation is
malformed or fails, :class:`JsonPatchError` is raised, the partially patched
copy is discarded and the caller's document is left untouched.

Pointers are parsed by :func:`parse_pointer`.  Each reference token is
unescaped with ``~1`` -> ``/`` then ``~0`` -> ``~``; any other ``~`` sequence
is rejected.  Array indices must be ``0`` or a decimal number without leading
zeros; ``-`` (one past the last element) is only valid as an ``add`` target.

Values compared by ``test`` follow JSON semantics: numbers compare by value
(``1`` equals ``1.0``), but booleans never equal numbers.

Only the Python standard library is used.
"""

import copy
import re

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")

_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a pointer is invalid or a patch operation cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into its unescaped reference tokens.

    ``""`` refers to the whole document and yields ``[]``.  Any other pointer
    must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} contains an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def _array_index(array: list, token: str, pointer: str, *, allow_end: bool) -> int:
    """Return the list index named by ``token``.

    With ``allow_end`` the index may equal ``len(array)`` (``-`` included),
    which is how ``add`` appends.
    """
    if allow_end and token == "-":
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _child(container, token: str, pointer: str):
    """Return the existing member of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into a scalar at {pointer!r}")


def _walk(document, tokens: list[str], pointer: str):
    for token in tokens:
        document = _child(document, token, pointer)
    return document


def resolve_pointer(document, pointer: str):
    """Return the value ``pointer`` refers to in ``document`` (never mutated)."""
    return _walk(document, parse_pointer(pointer), pointer)


def _parent(document, pointer: str):
    """Return ``(container, last_token)`` for a non-root ``pointer``."""
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("operation cannot target the document root")
    container = _walk(document, tokens[:-1], pointer)
    if not isinstance(container, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not an object or array")
    return container, tokens[-1]


def _add(document, pointer: str, value):
    if pointer == "":
        return value
    container, token = _parent(document, pointer)
    if isinstance(container, dict):
        container[token] = value
    else:
        container.insert(_array_index(container, token, pointer, allow_end=True), value)
    return document


def _remove(document, pointer: str):
    """Remove the value at ``pointer`` and return it."""
    container, token = _parent(document, pointer)
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found in {pointer!r}")
        return container.pop(token)
    return container.pop(_array_index(container, token, pointer, allow_end=False))


def _replace(document, pointer: str, value):
    if pointer == "":
        return value
    container, token = _parent(document, pointer)
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found in {pointer!r}")
        container[token] = value
    else:
        container[_array_index(container, token, pointer, allow_end=False)] = value
    return document


def _json_equal(left, right) -> bool:
    """Compare two JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _apply_operation(document, operation):
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown operation {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} operation is missing {member!r}")
    path = operation["path"]

    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(resolve_pointer(document, path), operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = operation["from"]
    if op == "copy":
        return _add(document, path, copy.deepcopy(resolve_pointer(document, source)))
    if source == path:
        resolve_pointer(document, source)
        return document
    source_tokens = parse_pointer(source)
    if parse_pointer(path)[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    return _add(document, path, _remove(document, source))


def apply_patch(document, patch: list):
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    Raises:
        JsonPatchError: when the patch is not a list, an operation is
            malformed, a pointer is invalid or missing, or a ``test`` fails.
            No partial result is ever returned and ``document`` is never
            mutated.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position}: {exc}") from None
    return working
