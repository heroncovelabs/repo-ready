"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

A patch is a list of operation objects, each with an ``op`` member naming one
of ``add``, ``remove``, ``replace``, ``move``, ``copy`` or ``test``, a
``path`` pointer, and ``value`` (``add``, ``replace``, ``test``) or ``from``
(``move``, ``copy``) as the operation requires.

Pointers are either ``""`` (the whole document) or a sequence of
``/``-prefixed reference tokens in which ``~1`` stands for ``/`` and ``~0``
for ``~``.  Any other use of ``~`` is rejected.  Array tokens must be ``0`` or
a decimal number without leading zeros; ``-`` (one past the last element) is
only accepted as the target of ``add``.

Patches are atomic: operations run against a deep copy of the document, so
when any operation fails a :class:`JsonPatchError` is raised and the caller's
document is left exactly as it was.  Values taken from the patch are copied
too, so the result never aliases the patch or the input.

Only the Python standard library is used.
"""

import copy
import re

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_REQUIRED_MEMBERS = {
    "add": ("value",),
    "remove": (),
    "replace": ("value",),
    "move": ("from",),
    "copy": ("from",),
    "test": ("value",),
}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or one of its operations fails."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or cannot be resolved."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPointerError(f"pointer {pointer!r} has an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def _array_index(array: list, token: str, pointer: str, *, allow_end: bool) -> int:
    """Return the index ``token`` names in ``array``, validating its range.

    With ``allow_end`` the index may equal ``len(array)`` (``-`` or an explicit
    number), which is where ``add`` inserts at the end.
    """
    if token == "-" and allow_end:
        return len(array)
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def _child(container, token: str, pointer: str):
    """Return the member of ``container`` that ``token`` refers to."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into a scalar at {pointer!r}")


def _walk(document, tokens: list[str], pointer: str):
    for token in tokens:
        document = _child(document, token, pointer)
    return document


def resolve_pointer(document, pointer: str):
    """Return the value ``pointer`` refers to inside ``document``.

    The returned value is the document's own object, not a copy; the document
    itself is never modified.
    """
    return _walk(document, parse_pointer(pointer), pointer)


def _parent(document, pointer: str) -> tuple[object, str]:
    """Return the container holding the target of a non-root ``pointer``."""
    tokens = parse_pointer(pointer)
    parent = _walk(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not an object or array")
    return parent, tokens[-1]


def _add(document, pointer: str, value):
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    return document


def _remove(document, pointer: str):
    """Detach the target of ``pointer`` and return ``(document, removed)``."""
    if pointer == "":
        raise JsonPatchError("cannot remove the whole document")
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        return document, parent.pop(token)
    return document, parent.pop(_array_index(parent, token, pointer, allow_end=False))


def _replace(document, pointer: str, value):
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        parent[token] = value
    else:
        parent[_array_index(parent, token, pointer, allow_end=False)] = value
    return document


def _json_equal(left, right) -> bool:
    """Compare two JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right


def _apply_operation(document, operation):
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown operation {op!r}")
    for member in ("path", *_REQUIRED_MEMBERS[op]):
        if member not in operation:
            raise JsonPatchError(f"{op} operation is missing {member!r}")
    path = operation["path"]
    parse_pointer(path)

    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, path)[0]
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
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document, patch: list):
    """Apply ``patch`` to ``document`` and return the patched result.

    The input document is never mutated.  If any operation fails, a
    :class:`JsonPatchError` (or :class:`JsonPointerError`) is raised and no
    partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = copy.deepcopy(document)
    for operation in patch:
        result = _apply_operation(result, operation)
    return result
