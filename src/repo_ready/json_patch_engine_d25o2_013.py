"""Apply RFC 6902 JSON Patch documents addressed by RFC 6901 JSON Pointers.

:func:`apply_patch` takes a JSON document (dicts, lists and scalars) and a
patch (a list of operation objects) and returns the patched document.  The
caller's document and patch are never mutated: every operation runs against a
private deep copy, so a failure in any operation discards all earlier changes
and leaves the input exactly as it was (atomic rollback).

Pointers
--------
:func:`parse_pointer` splits a pointer into reference tokens.  The empty
string addresses the whole document; any other pointer must start with
``/``.  Within a token ``~1`` decodes to ``/`` and ``~0`` to ``~`` (in that
order, so ``~01`` is the literal ``~1``); any other use of ``~`` is invalid.

Array indices must be ``0`` or a decimal integer without leading zeros.  The
token ``-`` (one past the end) is only accepted as the target of ``add``,
``move`` or ``copy``, where it appends.

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` follow RFC
6902 section 4.  The parent of a target location must exist, ``remove`` and
``replace`` need an existing target, ``move`` rejects a ``from`` location
that is a proper prefix of ``path``, and ``test`` compares values with JSON
semantics (``1 == 1.0`` but ``True != 1``).  Every failure raises
:class:`JsonPatchError`.

Only the Python standard library is used.
"""

import copy
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer"]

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
    """Return the unescaped reference tokens of an RFC 6901 JSON Pointer."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        stripped = raw.replace("~0", "").replace("~1", "")
        if "~" in stripped:
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return ``document`` with ``patch`` applied; the inputs are not mutated.

    Raises :class:`JsonPatchError` if any operation fails, in which case no
    change from the patch is visible anywhere.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return result


def _apply_operation(doc: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} requires member {member!r}")

    path = parse_pointer(operation["path"])
    if op == "add":
        return _add(doc, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(doc, path)
    if op == "replace":
        return _replace(doc, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_get(doc, path), operation["value"]):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return doc

    source = parse_pointer(operation["from"])
    value = _get(doc, source)
    if op == "copy":
        return _add(doc, path, copy.deepcopy(value))
    if source == path:
        return doc
    if path[: len(source)] == source:
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    return _add(_remove(doc, source), path, value)


def _array_index(container: list[Any], token: str, *, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return len(container)
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _get(doc: Any, tokens: list[str]) -> Any:
    current = doc
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"member {token!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, allow_end=False)]
        else:
            raise JsonPatchError(f"cannot traverse into scalar at token {token!r}")
    return current


def _parent(doc: Any, tokens: list[str]) -> Any:
    try:
        parent = _get(doc, tokens[:-1])
    except JsonPatchError as exc:
        raise JsonPatchError(f"parent does not exist: {exc}") from None
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError("parent is not an object or array")
    return parent


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(doc, tokens)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_array_index(parent, tokens[-1], allow_end=True), value)
    return doc


def _remove(doc: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _parent(doc, tokens)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"member {tokens[-1]!r} does not exist")
        del parent[tokens[-1]]
    else:
        del parent[_array_index(parent, tokens[-1], allow_end=False)]
    return doc


def _replace(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    _get(doc, tokens)
    parent = _parent(doc, tokens)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent[_array_index(parent, tokens[-1], allow_end=False)] = value
    return doc


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right
