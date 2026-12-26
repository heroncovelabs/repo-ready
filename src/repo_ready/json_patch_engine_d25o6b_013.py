"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) and returns the patched
document.  Patching is atomic: every operation runs against a private deep
copy of the input, so when any operation fails the partially patched copy is
discarded, the error propagates, and the caller's document is left exactly as
it was.  The caller's input is never mutated, even on success.

Pointers follow RFC 6901: ``""`` names the whole document, every other
pointer starts with ``/`` and its tokens are unescaped ``~1`` -> ``/`` then
``~0`` -> ``~``.  A ``~`` followed by anything else is rejected.  Array
indices must be ``0`` or a decimal without leading zeros; ``-`` (one past the
last element) is accepted only as the final token of an ``add`` target.

Errors raise :class:`JsonPointerError` for malformed or unresolvable pointers
and :class:`JsonPatchError` (its base class) for invalid operations, failed
``test`` operations and illegal moves.

Only the Python standard library is used.
"""

import copy
import re

__all__ = ["JsonPatchError", "JsonPointerError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")

_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or one of its operations fails."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw):
            raise JsonPointerError(f"invalid escape sequence in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(array: list, token: str, *, allow_end: bool) -> int:
    """Return the list position named by ``token``, validating its range.

    With ``allow_end`` the index may equal ``len(array)`` (written as the
    number or as ``-``), which is how ``add`` appends.
    """
    if allow_end and token == "-":
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range for length {len(array)}")
    return index


def _child(container, token: str):
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPointerError(f"cannot reference {token!r} inside a {type(container).__name__}")


def _resolve(document, tokens: list[str]):
    value = document
    for token in tokens:
        value = _child(value, token)
    return value


def resolve_pointer(document, pointer: str):
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    return _resolve(document, parse_pointer(pointer))


def _parent(document, tokens: list[str]):
    """Return the container that holds the last token; it must already exist."""
    parent = _resolve(document, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {tokens[-1]!r} is a {type(parent).__name__}, not a container")
    return parent


def _add(document, tokens: list[str], value):
    if not tokens:
        return value
    parent = _parent(document, tokens)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    else:
        parent.insert(_array_index(parent, key, allow_end=True), value)
    return document


def _remove(document, tokens: list[str]):
    """Remove and return the value at ``tokens``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found")
        return parent.pop(key)
    return parent.pop(_array_index(parent, key, allow_end=False))


def _replace(document, tokens: list[str], value):
    if not tokens:
        return value
    parent = _parent(document, tokens)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found")
        parent[key] = value
    else:
        parent[_array_index(parent, key, allow_end=False)] = value
    return document


def _move(document, from_tokens: list[str], tokens: list[str]):
    _resolve(document, from_tokens)
    if from_tokens == tokens:
        return document
    if tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError("cannot move a location into one of its own descendants")
    return _add(document, tokens, _remove(document, from_tokens))


def _json_equal(left, right) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _apply_operation(document, operation, position: int):
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {position} must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"operation {position} has unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"operation {position} ({op}) is missing {member!r}")

    tokens = parse_pointer(operation["path"])
    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, tokens)
        return document
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_resolve(document, tokens), operation["value"]):
            raise JsonPatchError(f"operation {position} (test) failed at {operation['path']!r}")
        return document

    from_tokens = parse_pointer(operation["from"])
    if op == "move":
        return _move(document, from_tokens, tokens)
    return _add(document, tokens, copy.deepcopy(_resolve(document, from_tokens)))


def apply_patch(document, patch: list):
    """Apply ``patch`` to ``document`` and return the patched result.

    Args:
        document: Any JSON-compatible value; it is never mutated.
        patch: List of RFC 6902 operation objects, applied in order.

    Returns:
        A new document with every operation applied.

    Raises:
        JsonPatchError: If the patch is malformed or any operation fails.  No
            partial result is returned: the working copy is discarded, which
            rolls back every earlier operation of the patch.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        working = _apply_operation(working, operation, position)
    return working
