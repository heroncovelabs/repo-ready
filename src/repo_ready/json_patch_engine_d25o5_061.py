"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

:func:`apply_patch` takes a JSON document and a list of patch operations and
returns a new document.  The caller's document and patch are never mutated:
the work is done on a deep copy, so a failure in any operation raises
:class:`JsonPatchError` and leaves nothing behind (atomic rollback).

Pointers
--------
A pointer is either the empty string (the whole document) or a sequence of
``/``-prefixed reference tokens.  Within a token ``~1`` decodes to ``/`` and
``~0`` decodes to ``~``; any other ``~`` sequence is an error.  Array indices
must be ``0`` or a decimal number without leading zeros.  ``-`` denotes the
position after the last element and is only valid for ``add``.

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` as defined
by RFC 6902.  ``move`` and ``copy`` require ``from``; ``add``, ``replace`` and
``test`` require ``value``.  ``move`` refuses to move a location into one of
its own descendants.
"""

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised for malformed pointers or patches and for failed operations."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into its unescaped reference tokens.

    Raises ``TypeError`` for non-string input and :class:`JsonPatchError`
    when the pointer is not empty and does not start with ``/``, or contains
    an invalid ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise TypeError(f"pointer must be a str, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw):
            raise JsonPatchError(f"invalid '~' escape in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _index(token: str, length: int, allow_end: bool, pointer: str) -> int:
    """Validate an array index token against a list of ``length`` items."""
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def _child(container: Any, token: str, pointer: str) -> Any:
    """Return the member or element of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found in pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, len(container), False, pointer)]
    raise JsonPatchError(f"cannot traverse into a scalar in pointer {pointer!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` designates inside ``document``.

    The document is not copied or modified.  Raises :class:`JsonPatchError`
    when any token does not exist.
    """
    node = document
    for token in parse_pointer(pointer):
        node = _child(node, token, pointer)
    return node


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    """Insert ``value`` at ``tokens``; returns the (possibly new) document."""
    if not tokens:
        return value
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            parent.append(value)
        else:
            parent.insert(_index(last, len(parent), True, pointer), value)
    else:
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    """Delete the member or element at ``tokens``; returns the document."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"member {last!r} not found in pointer {pointer!r}")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_index(last, len(parent), False, pointer)]
    else:
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return document


def _replace(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    """Overwrite the existing target at ``tokens`` with ``value``."""
    if not tokens:
        return value
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"member {last!r} not found in pointer {pointer!r}")
        parent[last] = value
    elif isinstance(parent, list):
        parent[_index(last, len(parent), False, pointer)] = value
    else:
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values; booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    return left == right


def _is_proper_prefix(prefix: list[str], tokens: list[str]) -> bool:
    return len(prefix) < len(tokens) and tokens[: len(prefix)] == prefix


def _check_operation(index: int, operation: Any) -> None:
    """Validate the shape of one patch operation."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    name = operation.get("op")
    if not isinstance(name, str) or name not in OPERATIONS:
        raise JsonPatchError(f"operation {index} has unknown or missing 'op': {name!r}")
    if not isinstance(operation.get("path"), str):
        raise JsonPatchError(f"operation {index} requires a string 'path'")
    if name in ("add", "replace", "test") and "value" not in operation:
        raise JsonPatchError(f"operation {index} ('{name}') requires 'value'")
    if name in ("move", "copy") and not isinstance(operation.get("from"), str):
        raise JsonPatchError(f"operation {index} ('{name}') requires a string 'from'")


def _apply_one(document: Any, operation: dict) -> Any:
    """Apply one validated operation and return the resulting document."""
    name = operation["op"]
    pointer = operation["path"]
    tokens = parse_pointer(pointer)

    if name == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]), pointer)
    if name == "replace":
        return _replace(document, tokens, copy.deepcopy(operation["value"]), pointer)
    if name == "remove":
        return _remove(document, tokens, pointer)
    if name == "test":
        actual = resolve_pointer(document, pointer)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at pointer {pointer!r}")
        return document

    source = operation["from"]
    source_tokens = parse_pointer(source)
    if name == "copy":
        value = copy.deepcopy(resolve_pointer(document, source))
        return _add(document, tokens, value, pointer)

    # move
    if _is_proper_prefix(source_tokens, tokens):
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {pointer!r}")
    value = resolve_pointer(document, source)
    document = _remove(document, source_tokens, source)
    return _add(document, tokens, value, pointer)


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply an RFC 6902 ``patch`` to ``document`` and return the result.

    Operations run in order on a deep copy of ``document``; if any operation
    fails, :class:`JsonPatchError` is raised and neither argument is changed.
    ``patch`` must be a list of operation objects.  Raises ``TypeError`` when
    ``patch`` is not a list.
    """
    if not isinstance(patch, list):
        raise TypeError(f"patch must be a list, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        _check_operation(index, operation)
        try:
            working = _apply_one(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({operation['op']}) failed: {exc}") from exc
    return working
