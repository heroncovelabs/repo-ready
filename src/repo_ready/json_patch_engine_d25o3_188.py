"""Apply RFC 6902 JSON Patch documents with atomic rollback (RFC 6901 pointers).

Public API
----------
``parse_pointer(pointer)``
    Split an RFC 6901 JSON Pointer into unescaped reference tokens.  ``""``
    names the whole document; every other pointer must start with ``/``.
    ``~1`` decodes to ``/`` and ``~0`` to ``~``; any other ``~`` sequence is
    rejected.
``resolve_pointer(document, pointer)``
    Return the value a pointer addresses.  Traversal never mutates input.
``apply_patch(document, patch)``
    Apply a list of RFC 6902 operations (``add``, ``remove``, ``replace``,
    ``move``, ``copy``, ``test``) and return the patched document.  The
    caller's ``document`` and ``patch`` are never modified.  Operations are
    applied to a private deep copy, so when any operation fails the error is
    raised and no partial result escapes: the input is left exactly as it was.

Rules enforced beyond the RFC's text
------------------------------------
* Array indices are canonical decimal integers (``0`` or no leading zeros).
  ``-`` is only valid as the target of ``add`` (append).  Indices beyond the
  array bounds are errors.
* A missing parent container is an error; ``add`` never creates intermediate
  objects.
* ``move`` may not place a value inside its own source (``from`` is a proper
  prefix of ``path``).
* ``remove`` of the whole document (path ``""``) is rejected.
* ``test`` compares JSON values: booleans never equal numbers, and object
  member order is irrelevant.

Errors
------
``JsonPatchError`` (malformed patch or failed operation) is a ``ValueError``;
``JsonPointerError`` (malformed or unresolvable pointer) is a subclass of it.
``apply_patch`` reports the index of the failing operation in its message.
Non-string pointers raise ``TypeError``.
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
]

OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or an operation cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of an RFC 6901 pointer.

    ``""`` gives ``[]``.  Raises ``JsonPointerError`` when a non-empty pointer
    does not start with ``/`` or contains an invalid ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise TypeError(f"pointer must be a str, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE.search(raw):
            raise JsonPointerError(f"invalid '~' escape in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, pointer: str) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in pointer {pointer!r}")
    return int(token)


def _child(container: Any, token: str, pointer: str) -> Any:
    """Return the existing member ``token`` of ``container`` (no copy)."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found in pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        index = _array_index(token, pointer)
        if index >= len(container):
            raise JsonPointerError(f"index {index} out of range in pointer {pointer!r}")
        return container[index]
    raise JsonPointerError(f"cannot traverse a scalar in pointer {pointer!r}")


def _walk(document: Any, tokens: list[str], pointer: str) -> Any:
    node = document
    for token in tokens:
        node = _child(node, token, pointer)
    return node


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value addressed by ``pointer`` within ``document``."""
    return _walk(document, parse_pointer(pointer), pointer)


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_json_equal(left[key], right[key]) for key in left)
        )
    if isinstance(left, list):
        return (
            isinstance(right, list)
            and len(left) == len(right)
            and all(_json_equal(a, b) for a, b in zip(left, right))
        )
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1], pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            index = _array_index(key, pointer)
            if index > len(parent):
                raise JsonPointerError(f"index {index} out of range in pointer {pointer!r}")
            parent.insert(index, value)
    else:
        raise JsonPointerError(f"cannot add into a scalar in pointer {pointer!r}")
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _walk(document, tokens[:-1], pointer)
    key = tokens[-1]
    # Validates existence and bounds before mutating.
    _child(parent, key, pointer)
    if isinstance(parent, dict):
        del parent[key]
    else:
        del parent[_array_index(key, pointer)]
    return document


def _replace(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1], pointer)
    key = tokens[-1]
    _child(parent, key, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    else:
        parent[_array_index(key, pointer)] = value
    return document


def _require(op: dict, member: str) -> Any:
    if member not in op:
        raise JsonPatchError(f"operation {op.get('op')!r} requires member {member!r}")
    return op[member]


def _apply_one(document: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = op.get("op")
    if name not in OPERATIONS:
        raise JsonPatchError(f"unknown operation {name!r}")
    path = _require(op, "path")
    if not isinstance(path, str):
        raise JsonPatchError("path must be a string")
    tokens = parse_pointer(path)

    if name == "add":
        return _add(document, tokens, _require(op, "value"), path)
    if name == "replace":
        return _replace(document, tokens, _require(op, "value"), path)
    if name == "remove":
        return _remove(document, tokens, path)
    if name == "test":
        expected = _require(op, "value")
        actual = _walk(document, tokens, path)
        if not _json_equal(actual, expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = _require(op, "from")
    if not isinstance(source, str):
        raise JsonPatchError("from must be a string")
    source_tokens = parse_pointer(source)
    if name == "copy":
        value = copy.deepcopy(_walk(document, source_tokens, source))
        return _add(document, tokens, value, path)

    # move
    if len(tokens) > len(source_tokens) and tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value = _walk(document, source_tokens, source)
    document = _remove(document, source_tokens, source)
    return _add(document, tokens, value, path)


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Apply RFC 6902 ``patch`` to a deep copy of ``document`` and return it.

    The inputs are never modified.  If any operation fails, a
    ``JsonPatchError`` naming the failing operation index is raised and no
    result is returned, so the caller's data is unchanged.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for position, op in enumerate(patch):
        try:
            working = _apply_one(working, op)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {position} failed: {exc}") from exc
    return working
