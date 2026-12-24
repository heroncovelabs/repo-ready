"""Apply RFC 6902 JSON Patch documents with atomic rollback.

Targets are addressed with RFC 6901 JSON Pointers: ``""`` is the whole
document and every other pointer is a sequence of ``/``-prefixed reference
tokens in which ``~1`` stands for ``/`` and ``~0`` for ``~``.  Any other use
of ``~`` is rejected.

Array reference tokens must be ``0`` or a decimal number without leading
zeros.  The ``-`` token (one past the last element) is accepted only as the
target of ``add``, ``move`` and ``copy``.

:func:`apply_patch` never mutates its arguments.  All operations run against
a deep copy of the document, so when any operation fails a
:class:`JsonPatchError` is raised and the caller's document is exactly as it
was: either the whole patch applies or none of it does.

``test`` compares values by JSON semantics: ``true`` is not equal to ``1``,
while ``1`` and ``1.0`` are equal.

Only the Python standard library is used.
"""

import copy
from typing import Any

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_VALUE_OPS = ("add", "replace", "test")
_FROM_OPS = ("move", "copy")


class JsonPointerError(ValueError):
    """Raised for a malformed JSON Pointer or one that cannot be resolved."""


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or one of its operations fails."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    return [_unescape(token, pointer) for token in pointer[1:].split("/")]


def _unescape(token: str, pointer: str) -> str:
    parts = token.split("~")
    for part in parts[1:]:
        if not part or part[0] not in "01":
            raise JsonPointerError(f"pointer {pointer!r} has an invalid '~' escape")
    # Decoding ~1 before ~0 would turn "~01" into "/" instead of "~1".
    return parts[0] + "".join(("~" if p[0] == "0" else "/") + p[1:] for p in parts[1:])


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``.

    The document is only read; the returned value is the live object, not a
    copy.
    """
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"pointer {pointer!r}: member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPointerError(f"pointer {pointer!r}: cannot index into {type(container).__name__}")


def _array_index(array: list, token: str, pointer: str, *, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPointerError(f"pointer {pointer!r}: '-' does not refer to an existing element")
    if not (token.isascii() and token.isdigit()) or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"pointer {pointer!r}: {token!r} is not a valid array index")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"pointer {pointer!r}: index {index} is out of range")
    return index


def _split_parent(document: Any, pointer: str) -> tuple[Any, str]:
    """Return the container holding ``pointer``'s target and the last token."""
    tokens = parse_pointer(pointer)
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"pointer {pointer!r}: parent is not an object or array")
    return parent, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _split_parent(document, pointer)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    return document


def _remove(document: Any, pointer: str) -> tuple[Any, Any]:
    """Remove the target of ``pointer``; return ``(document, removed_value)``."""
    if pointer == "":
        raise JsonPointerError("cannot remove the document root")
    parent, token = _split_parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"pointer {pointer!r}: member {token!r} does not exist")
        return document, parent.pop(token)
    return document, parent.pop(_array_index(parent, token, pointer, allow_end=False))


def _replace(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _split_parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"pointer {pointer!r}: member {token!r} does not exist")
        parent[token] = value
    else:
        parent[_array_index(parent, token, pointer, allow_end=False)] = value
    return document


def _move(document: Any, source: str, pointer: str) -> Any:
    source_tokens = parse_pointer(source)
    target_tokens = parse_pointer(pointer)
    if source_tokens == target_tokens:
        resolve_pointer(document, source)
        return document
    if target_tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {pointer!r}")
    document, value = _remove(document, source)
    return _add(document, pointer, value)


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values, treating booleans as distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(map(json_equal, left, right))
    return left == right


def _validate_operation(operation: Any, index: int) -> None:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    op = operation.get("op")
    if op not in OPERATIONS:
        raise JsonPatchError(f"operation {index} has unknown op {op!r}")
    if not isinstance(operation.get("path"), str):
        raise JsonPatchError(f"operation {index} ({op}) requires a string 'path'")
    if op in _VALUE_OPS and "value" not in operation:
        raise JsonPatchError(f"operation {index} ({op}) requires 'value'")
    if op in _FROM_OPS and not isinstance(operation.get("from"), str):
        raise JsonPatchError(f"operation {index} ({op}) requires a string 'from'")


def _apply_operation(document: Any, operation: dict) -> Any:
    op = operation["op"]
    path = operation["path"]
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "move":
        return _move(document, operation["from"], path)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, operation["from"]))
        return _add(document, path, value)
    if not json_equal(resolve_pointer(document, path), operation["value"]):
        raise JsonPatchError(f"test failed: value at {path!r} does not match")
    return document


def apply_patch(document: Any, patch: list) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` if the patch is malformed or any operation
    fails; in that case no change is visible because ``document`` itself is
    never modified.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    for index, operation in enumerate(patch):
        _validate_operation(operation, index)
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except (JsonPointerError, JsonPatchError) as exc:
            raise JsonPatchError(f"operation {index} ({operation['op']}) failed: {exc}") from exc
    return working
