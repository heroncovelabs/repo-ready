"""Apply RFC 6902 JSON Patch documents with atomic rollback.

Pointers follow RFC 6901: a pointer is either ``""`` (the whole document) or
a sequence of ``/``-prefixed reference tokens in which ``~1`` stands for
``/`` and ``~0`` for ``~``.  Any other ``~`` escape is rejected.

Array indices must be ``0`` or a decimal number without leading zeros.  The
``-`` token (one past the last element) is accepted only as the target of an
``add``.  Every operation other than ``add`` requires its target to exist, and
``add`` requires the target's parent to exist.

:func:`apply_patch` never mutates the caller's document.  Operations run
against a deep copy, so when any operation fails a :class:`JsonPatchError` is
raised and no partial result escapes: the patch is applied atomically or not
at all.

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
    """Raised when a pointer or patch is invalid or cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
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
    # ~1 must be decoded before ~0 so that "~01" yields "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def _array_index(array: list, token: str, *, allow_end: bool) -> int:
    if allow_end and token == "-":
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range for length {len(array)}")
    return index


def _child(container: object, token: str) -> object:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into scalar with token {token!r}")


def _walk(document: object, tokens: list[str]) -> object:
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document: object, pointer: str) -> object:
    """Return the value ``pointer`` references inside ``document``."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left: object, right: object) -> bool:
    """Compare JSON values without Python's ``True == 1`` coercion."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _add(document: object, tokens: list[str], value: object) -> object:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, key, allow_end=True), value)
    else:
        raise JsonPatchError(f"parent of {key!r} is not a container")
    return document


def _remove(document: object, tokens: list[str]) -> object:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        return parent.pop(key)
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, key, allow_end=False))
    raise JsonPatchError(f"parent of {key!r} is not a container")


def _apply_operation(document: object, operation: object, position: int) -> object:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {position} must be an object")
    op = operation.get("op")
    if not isinstance(op, str) or op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"operation {position} has unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"operation {position} ({op}) is missing {member!r}")

    path = parse_pointer(operation["path"])
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        _walk(document, path)
        if not path:
            return copy.deepcopy(operation["value"])
        _remove(document, path)
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_walk(document, path), operation["value"]):
            raise JsonPatchError(f"operation {position} (test) failed at {operation['path']!r}")
        return document

    source = parse_pointer(operation["from"])
    if op == "copy":
        return _add(document, path, copy.deepcopy(_walk(document, source)))
    # op == "move"
    if path == source:
        _walk(document, source)
        return document
    if path[: len(source)] == source:
        raise JsonPatchError(
            f"operation {position} (move) cannot move {operation['from']!r} into its own descendant"
        )
    return _add(document, path, _remove(document, source))


def apply_patch(document: object, patch: list) -> object:
    """Return ``document`` with ``patch`` applied, leaving the input untouched.

    The patch is atomic: if any operation fails, :class:`JsonPatchError` is
    raised and no partially patched document is produced.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        working = _apply_operation(working, operation, position)
    return working
