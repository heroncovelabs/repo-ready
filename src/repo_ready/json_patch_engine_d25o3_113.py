"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

Public API
----------
``unescape_token(token)``
    Decode one reference token: ``~1`` becomes ``/`` and ``~0`` becomes ``~``.
    Any other ``~`` sequence (including a trailing ``~``) is rejected.
``parse_pointer(pointer)``
    Split a JSON Pointer into unescaped reference tokens.  ``""`` is the whole
    document and yields ``[]``; a non-empty pointer must start with ``/``.
``resolve_pointer(document, pointer)``
    Return the value a pointer refers to.  Traversal goes through dicts (by
    member name) and lists (by array index).  Array indices must be ``0`` or a
    decimal number without leading zeros and must be in range.
``apply_patch(document, patch)``
    Apply a list of RFC 6902 operations (``add``, ``remove``, ``replace``,
    ``move``, ``copy``, ``test``) and return the patched document.

Atomicity and purity
--------------------
The caller's ``document`` and ``patch`` are never mutated.  Operations run on a
deep copy of the document, so when any operation fails the error propagates
and no partial result is returned; the caller's document is unchanged.

Errors
------
All errors derive from :class:`JsonPatchError`.  Malformed pointers raise
:class:`PointerError`; malformed patches and failed operations (missing
members or parents, bad indices, failed ``test``, a move of a location into
its own descendant, and so on) raise :class:`PatchError`.  The message names the
zero-based index of the failing operation.

Only the Python standard library is used.
"""

import copy
import re

__all__ = [
    "JsonPatchError",
    "PatchError",
    "PointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
    "unescape_token",
]

OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(Exception):
    """Base class for every error raised by this module."""


class PointerError(JsonPatchError):
    """A JSON Pointer is malformed or cannot be traversed."""


class PatchError(JsonPatchError):
    """A patch document is malformed or an operation cannot be applied."""


def unescape_token(token: str) -> str:
    """Decode one RFC 6901 reference token.

    Raises:
        PointerError: If ``token`` is not a string or contains a ``~`` that is
            not followed by ``0`` or ``1``.
    """
    if not isinstance(token, str):
        raise PointerError(f"reference token must be a str, got {type(token).__name__}")
    if _BAD_ESCAPE_RE.search(token):
        raise PointerError(f"invalid escape sequence in token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of a JSON Pointer.

    Raises:
        PointerError: If ``pointer`` is not a string, does not start with ``/``
            (when non-empty), or contains an invalid ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise PointerError(f"pointer must be a str, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(part) for part in pointer[1:].split("/")]


def _parse_index(token: str, allow_dash: bool) -> int | None:
    """Return the array index for ``token``; ``None`` means ``-`` (append)."""
    if token == "-":
        if allow_dash:
            return None
        raise PointerError("'-' is not a valid index here")
    if not _INDEX_RE.fullmatch(token):
        raise PointerError(f"invalid array index {token!r}")
    return int(token)


def _child(container, token: str):
    """Return the direct child of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise PatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        index = _parse_index(token, allow_dash=False)
        if index >= len(container):
            raise PatchError(f"array index {index} is out of range")
        return container[index]
    raise PatchError(f"cannot traverse into a scalar at {token!r}")


def resolve_pointer(document, pointer: str):
    """Return the value that ``pointer`` designates inside ``document``.

    Raises:
        PointerError: If the pointer is malformed.
        PatchError: If a member or index along the way does not exist.
    """
    current = document
    for token in parse_pointer(pointer):
        current = _child(current, token)
    return current


def _parent_and_last(document, tokens: list[str]):
    """Return ``(parent, last_token)``; the parent must exist."""
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token)
    return parent, tokens[-1]


def _add(document, tokens: list[str], value):
    if not tokens:
        return copy.deepcopy(value)
    parent, last = _parent_and_last(document, tokens)
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        index = _parse_index(last, allow_dash=True)
        if index is None:
            index = len(parent)
        if index > len(parent):
            raise PatchError(f"array index {index} is out of range for add")
        parent.insert(index, value)
    else:
        raise PatchError("add target parent is not a container")
    return document


def _remove(document, tokens: list[str]):
    if not tokens:
        raise PatchError("cannot remove the whole document")
    parent, last = _parent_and_last(document, tokens)
    if isinstance(parent, dict):
        if last not in parent:
            raise PatchError(f"member {last!r} does not exist")
        del parent[last]
    elif isinstance(parent, list):
        index = _parse_index(last, allow_dash=False)
        if index >= len(parent):
            raise PatchError(f"array index {index} is out of range for remove")
        del parent[index]
    else:
        raise PatchError("remove target parent is not a container")
    return document


def _replace(document, tokens: list[str], value):
    if not tokens:
        return copy.deepcopy(value)
    # Resolving the full path checks that the target exists.
    _resolve_tokens(document, tokens)
    parent, last = _parent_and_last(document, tokens)
    if isinstance(parent, dict):
        parent[last] = value
    else:
        parent[_parse_index(last, allow_dash=False)] = value
    return document


def _resolve_tokens(document, tokens: list[str]):
    current = document
    for token in tokens:
        current = _child(current, token)
    return current


def _json_equal(left, right) -> bool:
    """Compare two JSON values; booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _require_str(op: dict, key: str) -> str:
    if key not in op:
        raise PatchError(f"operation is missing {key!r}")
    if not isinstance(op[key], str):
        raise PatchError(f"{key!r} must be a string")
    return op[key]


def _apply_operation(document, op):
    if not isinstance(op, dict):
        raise PatchError("operation must be an object")
    name = op.get("op")
    if not isinstance(name, str) or name not in OPERATIONS:
        raise PatchError(f"unknown operation {name!r}")
    path = parse_pointer(_require_str(op, "path"))

    if name in ("add", "replace", "test") and "value" not in op:
        raise PatchError(f"{name} operation is missing 'value'")
    if name in ("move", "copy"):
        source = parse_pointer(_require_str(op, "from"))

    if name == "add":
        return _add(document, path, copy.deepcopy(op["value"]))
    if name == "replace":
        return _replace(document, path, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(document, path)
    if name == "test":
        if not _json_equal(_resolve_tokens(document, path), op["value"]):
            raise PatchError(f"test failed at {op['path']!r}")
        return document
    if name == "copy":
        value = copy.deepcopy(_resolve_tokens(document, source))
        return _add(document, path, value)
    # move
    if len(path) > len(source) and path[: len(source)] == source:
        raise PatchError("cannot move a location into its own descendant")
    value = _resolve_tokens(document, source)
    document = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document, patch):
    """Apply an RFC 6902 patch to ``document`` and return the result.

    Args:
        document: Any JSON value (dict, list or scalar).  Not modified.
        patch: A list of operation objects, each with an ``op`` member and a
            ``path`` string, plus ``value`` (add, replace, test) or ``from``
            (move, copy).  Not modified.

    Returns:
        A new document with every operation applied in order.

    Raises:
        PatchError: If the patch is malformed or any operation fails.  The
            input document is left untouched and no partial result is returned.
        PointerError: If a pointer in an operation is malformed.
    """
    if not isinstance(patch, list):
        raise PatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    work = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            work = _apply_operation(work, op)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return work
