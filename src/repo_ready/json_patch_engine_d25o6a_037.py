"""Apply RFC 6902 JSON Patch documents with atomic rollback.

JSON Pointers follow RFC 6901: ``""`` addresses the whole document, and every
other pointer starts with ``/``.  Reference tokens are unescaped in one pass
(``~1`` becomes ``/`` and ``~0`` becomes ``~``); any other ``~`` sequence is
rejected.  Array tokens must be canonical indices (``0`` or a non-zero digit
run without a sign or leading zeros).  ``add`` on an array also accepts the
``-`` token, which appends.

Operations
----------
``add``      insert or set the value at ``path``; the parent must exist.
``remove``   delete the value at ``path``; the target must exist.
``replace``  overwrite the value at ``path``; the target must exist.
``move``     remove the value at ``from`` and add it at ``path``.  ``from``
             must not be a proper prefix of ``path`` (no moving a location into
             its own descendant).
``copy``     add a deep copy of the value at ``from`` to ``path``.
``test``     succeed only when the value at ``path`` equals ``value``.  JSON
             equality is used, so ``true`` never equals ``1``.

Atomicity
---------
:func:`apply_patch` works on a deep copy of the document.  If any operation
fails, the copy is discarded and :class:`JsonPatchError` is raised, so the
caller's document is never partially modified.  The result is always a fresh
structure that shares no containers with the inputs.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = [
    "OPERATIONS",
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
    "unescape_token",
]

OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})

_CANONICAL_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_TILDE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a patch or pointer is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer string is malformed."""


def unescape_token(token: str) -> str:
    """Return the RFC 6901 unescaped form of one reference token.

    Raises:
        TypeError: when ``token`` is not a ``str``.
        JsonPointerError: when ``~`` is followed by anything but ``0`` or ``1``.
    """
    if not isinstance(token, str):
        raise TypeError(f"token must be a str, got {type(token).__name__}")
    if _BAD_TILDE.search(token):
        raise JsonPointerError(f"invalid escape sequence in token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` gives ``[]`` (the whole document); ``"/a/b"`` gives ``["a", "b"]``
    and ``"/"`` gives ``[""]``.

    Raises:
        TypeError: when ``pointer`` is not a ``str``.
        JsonPointerError: when a non-empty pointer does not start with ``/``
            or contains an invalid ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise TypeError(f"pointer must be a str, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(token) for token in pointer.split("/")[1:]]


def _array_index(token: str, length: int, *, allow_end: bool = False, allow_dash: bool = False) -> int:
    """Validate an array reference token against an array of ``length`` items."""
    if allow_dash and token == "-":
        return length
    if not _CANONICAL_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range for length {length}")
    return index


def _child(container: Any, token: str) -> Any:
    """Return the existing member ``token`` of ``container``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container))]
    raise JsonPatchError(f"cannot descend into scalar with token {token!r}")


def _get(document: Any, tokens: list[str]) -> Any:
    current = document
    for token in tokens:
        current = _child(current, token)
    return current


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` addresses inside ``document``.

    Raises:
        JsonPointerError: when the pointer is malformed.
        JsonPatchError: when the pointer addresses a missing location.
    """
    return _get(document, parse_pointer(pointer))


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _get(document, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, list):
        parent.insert(_array_index(last, len(parent), allow_end=True, allow_dash=True), value)
    elif isinstance(parent, dict):
        parent[last] = value
    else:
        raise JsonPatchError(f"cannot add to scalar parent at {last!r}")
    return document


def _remove(document: Any, tokens: list[str]) -> tuple[Any, Any]:
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _get(document, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, list):
        removed = parent.pop(_array_index(last, len(parent)))
    elif isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"member {last!r} does not exist")
        removed = parent.pop(last)
    else:
        raise JsonPatchError(f"cannot remove from scalar parent at {last!r}")
    return document, removed


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _get(document, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, list):
        parent[_array_index(last, len(parent))] = value
    elif isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"member {last!r} does not exist")
        parent[last] = value
    else:
        raise JsonPatchError(f"cannot replace inside scalar parent at {last!r}")
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values, treating booleans as distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return False


def _require_str(op: dict, key: str, index: int) -> str:
    if key not in op:
        raise JsonPatchError(f"operation {index}: missing '{key}'")
    if not isinstance(op[key], str):
        raise JsonPatchError(f"operation {index}: '{key}' must be a string")
    return op[key]


def _apply_one(document: Any, op: Any, index: int) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation {index}: must be an object")
    kind = op.get("op")
    if kind not in OPERATIONS:
        raise JsonPatchError(f"operation {index}: unknown op {kind!r}")
    raw_path = _require_str(op, "path", index)
    path = parse_pointer(raw_path)

    if kind in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError(f"operation {index}: '{kind}' requires 'value'")

    if kind == "add":
        return _add(document, path, copy.deepcopy(op["value"]))
    if kind == "replace":
        return _replace(document, path, copy.deepcopy(op["value"]))
    if kind == "remove":
        return _remove(document, path)[0]
    if kind == "test":
        actual = _get(document, path)
        if not _json_equal(actual, op["value"]):
            raise JsonPatchError(f"operation {index}: test failed at {raw_path!r}")
        return document

    source = parse_pointer(_require_str(op, "from", index))
    if kind == "copy":
        value = copy.deepcopy(_get(document, source))
        return _add(document, path, value)

    # kind == "move"
    if len(path) > len(source) and path[: len(source)] == source:
        raise JsonPatchError(f"operation {index}: cannot move a location into its own descendant")
    if source == path:
        _get(document, source)
        return document
    value = _get(document, source)
    document, _ = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list) -> Any:
    """Apply an RFC 6902 ``patch`` to a copy of ``document`` and return it.

    The input document and patch are never modified.  Operations run in order
    against the evolving copy; if any fails, nothing is returned and the
    caller's document is untouched.

    Raises:
        TypeError: when ``patch`` is not a list.
        JsonPatchError: when an operation is malformed or cannot be applied
            (includes :class:`JsonPointerError`).
    """
    if not isinstance(patch, list):
        raise TypeError(f"patch must be a list, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        working = _apply_one(working, op, index)
    return working
