"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON-like document built
from dicts, lists and scalars.  The patch is atomic: every operation runs
against a deep copy of the input, so the caller's document is never mutated
and, if any operation fails, no partial result escapes -- a
:class:`JsonPatchError` is raised and the original is left untouched.

Pointers are parsed by :func:`parse_pointer`: ``""`` addresses the whole
document, every other pointer must start with ``/``, and the escapes ``~1``
(``/``) and ``~0`` (``~``) are decoded in that order.  A ``~`` followed by
anything else is rejected.

Array indices must be ``0`` or a decimal number without leading zeros.  The
``-`` token (one past the last element) is accepted only as the target of
``add``.  Missing parents, out-of-range indices and moving a location into
one of its own descendants all raise :class:`JsonPatchError`.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def _array_index(container: list, token: str, pointer: str, *, allow_end: bool) -> int:
    """Return the list index for ``token``; ``allow_end`` permits ``len``/``-``."""
    if token == "-":
        if allow_end:
            return len(container)
        raise JsonPatchError(f"'-' index is not valid here in pointer {pointer!r}")
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def _child(node: Any, token: str, pointer: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise JsonPatchError(f"member {token!r} not found for pointer {pointer!r}")
        return node[token]
    if isinstance(node, list):
        return node[_array_index(node, token, pointer, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into a scalar for pointer {pointer!r}")


def _walk(document: Any, tokens: list[str], pointer: str) -> Any:
    node = document
    for token in tokens:
        node = _child(node, token, pointer)
    return node


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    return _walk(document, parse_pointer(pointer), pointer)


def _parent(document: Any, pointer: str) -> tuple[Any, str]:
    """Return the container holding ``pointer``'s target and the last token."""
    tokens = parse_pointer(pointer)
    parent = _walk(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of pointer {pointer!r} is not a container")
    return parent, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    return document


def _remove(document: Any, pointer: str) -> tuple[Any, Any]:
    """Remove the target of ``pointer``; return ``(document, removed_value)``."""
    if pointer == "":
        raise JsonPatchError("cannot remove the whole document")
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found for pointer {pointer!r}")
        return document, parent.pop(token)
    return document, parent.pop(_array_index(parent, token, pointer, allow_end=False))


def _replace(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found for pointer {pointer!r}")
        parent[token] = value
    else:
        parent[_array_index(parent, token, pointer, allow_end=False)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare with JSON semantics, so ``True`` and ``1`` are not equal."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right


def _member(operation: dict, name: str, index: int) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation {index} is missing {name!r}")
    return operation[name]


def _pointer_member(operation: dict, name: str, index: int) -> str:
    pointer = _member(operation, name, index)
    parse_pointer(pointer)
    return pointer


def _apply_operation(document: Any, operation: Any, index: int) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    op = _member(operation, "op", index)
    path = _pointer_member(operation, "path", index)

    if op == "add":
        return _add(document, path, copy.deepcopy(_member(operation, "value", index)))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(_member(operation, "value", index)))
    if op == "test":
        expected = _member(operation, "value", index)
        if not _json_equal(resolve_pointer(document, path), expected):
            raise JsonPatchError(f"test failed at operation {index} for pointer {path!r}")
        return document
    if op == "copy":
        source = _pointer_member(operation, "from", index)
        return _add(document, path, copy.deepcopy(resolve_pointer(document, source)))
    if op == "move":
        source = _pointer_member(operation, "from", index)
        if source == path:
            resolve_pointer(document, source)
            return document
        source_tokens = parse_pointer(source)
        if parse_pointer(path)[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(
                f"cannot move {source!r} into its own descendant {path!r}"
            )
        document, value = _remove(document, source)
        return _add(document, path, value)
    raise JsonPatchError(f"operation {index} has unknown op {op!r}")


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Apply ``patch`` atomically and return the patched copy of ``document``.

    The input document is never mutated.  If any operation fails, a
    :class:`JsonPatchError` is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        result = _apply_operation(result, operation, index)
    return result
