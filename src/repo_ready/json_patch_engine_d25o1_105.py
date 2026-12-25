"""Apply RFC 6902 JSON Patch documents addressed by RFC 6901 JSON Pointers.

:func:`apply_patch` runs every operation (``add``, ``remove``, ``replace``,
``move``, ``copy`` and ``test``) against a deep copy of the target document
and returns that copy.  The patch is atomic: if any operation fails, a
:class:`JsonPatchError` is raised and the partially patched copy is
discarded, so the caller's document is never mutated, whatever the outcome.
Values taken from the patch are deep-copied too, so the result never aliases
the patch.

Pointers are validated strictly: they must be empty or start with ``/``, and
``~`` must be followed by ``0`` (``~``) or ``1`` (``/``).  Array indices must
be ``0`` or a decimal number without leading zeros; ``-`` (one past the last
element) is only accepted as the target of ``add``.  Adding requires the
parent container to exist, and a value cannot be moved into one of its own
descendants.

``test`` compares values with JSON semantics: ``true`` is not ``1`` and
``1`` equals ``1.0``.

Only the Python standard library is used.
"""

import copy
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer"]

_MISSING = object()


class JsonPatchError(ValueError):
    """Raised when a pointer or patch is invalid or cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        rest = raw
        while "~" in rest:
            rest = rest[rest.index("~") + 1 :]
            if not rest or rest[0] not in "01":
                raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        # Order matters: "~01" must decode to "~1", not "/".
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, array: list, pointer: str, *, for_add: bool = False) -> int:
    """Resolve ``token`` to an index into ``array`` or raise."""
    if token == "-":
        if for_add:
            return len(array)
        raise JsonPatchError(f"'-' index is only valid for add in {pointer!r}")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if for_add else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _resolve(document: Any, tokens: list[str], pointer: str) -> Any:
    """Return the value at ``tokens`` or raise if it does not exist."""
    node = document
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchError(f"path {pointer!r} does not exist")
            node = node[token]
        elif isinstance(node, list):
            node = node[_array_index(token, node, pointer)]
        else:
            raise JsonPatchError(f"path {pointer!r} traverses a non-container value")
    return node


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    """Return the container that holds the last token of ``tokens``."""
    parent = _resolve(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not an object or array")
    return parent


def _add(document: Any, tokens: list[str], pointer: str, value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    else:
        parent.insert(_array_index(key, parent, pointer, for_add=True), value)
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> tuple[Any, Any]:
    """Remove the value at ``tokens``; return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        return document, parent.pop(key)
    return document, parent.pop(_array_index(key, parent, pointer))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare two values with JSON semantics (booleans are not numbers)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right


def _field(operation: dict, name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation {operation.get('op')!r} is missing {name!r}")
    return operation[name]


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("each patch operation must be an object")
    op = _field(operation, "op")
    path = _field(operation, "path")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, path, copy.deepcopy(_field(operation, "value")))
    if op == "remove":
        return _remove(document, tokens, path)[0]
    if op == "replace":
        value = copy.deepcopy(_field(operation, "value"))
        _resolve(document, tokens, path)
        if not tokens:
            return value
        parent = _parent(document, tokens, path)
        key = tokens[-1]
        index = key if isinstance(parent, dict) else _array_index(key, parent, path)
        parent[index] = value
        return document
    if op in ("move", "copy"):
        source = _field(operation, "from")
        source_tokens = parse_pointer(source)
        if op == "move":
            if source_tokens == tokens:
                _resolve(document, tokens, path)
                return document
            if tokens[: len(source_tokens)] == source_tokens:
                raise JsonPatchError(f"cannot move {source!r} into its descendant {path!r}")
            document, value = _remove(document, source_tokens, source)
        else:
            value = copy.deepcopy(_resolve(document, source_tokens, source))
        return _add(document, tokens, path, value)
    if op == "test":
        expected = _field(operation, "value")
        if not _json_equal(_resolve(document, tokens, path), expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    raise JsonPatchError(f"unknown operation {op!r}")


def apply_patch(document: Any, patch: list) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    The caller's ``document`` and ``patch`` are never mutated.  If any
    operation fails, :class:`JsonPatchError` is raised and no change is
    visible to the caller.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return working
