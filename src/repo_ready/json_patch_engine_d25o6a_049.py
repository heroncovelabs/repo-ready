"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a sequence of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document built from
dicts, lists and scalars.  Application is atomic: operations run against a
deep copy of the document, so if any operation fails a
:class:`JsonPatchError` is raised and the caller's document is left exactly
as it was.  The caller's input is never mutated, even on success.

JSON Pointers are parsed by :func:`parse_pointer`.  ``~1`` decodes to ``/``
and ``~0`` to ``~`` (in that order, so ``~01`` decodes to ``~1``); any other
``~`` sequence is rejected.  Array indices must be ``0`` or a decimal number
without leading zeros; ``-`` (one past the last element) is accepted only as
the target of ``add``, ``move`` or ``copy``.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

_OPS = ("add", "remove", "replace", "move", "copy", "test")
_MISSING = object()
_BAD_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE.search(raw):
            raise JsonPatchError(f"invalid escape sequence in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references in ``document``."""
    return _get(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` if any operation is malformed or fails;
    in that case no change is visible to the caller.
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
    if op not in _OPS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _member(operation, "path")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(doc, tokens, copy.deepcopy(_member(operation, "value")), path)
    if op == "remove":
        return _remove(doc, tokens, path)[0]
    if op == "replace":
        value = copy.deepcopy(_member(operation, "value"))
        if not tokens:
            return value
        doc = _remove(doc, tokens, path)[0]
        return _add(doc, tokens, value, path)
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(_get(doc, tokens, path), expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return doc

    source = _member(operation, "from")
    from_tokens = parse_pointer(source)
    if op == "copy":
        value = copy.deepcopy(_get(doc, from_tokens, source))
        return _add(doc, tokens, value, path)
    if from_tokens == tokens:
        _get(doc, from_tokens, source)
        return doc
    if tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    doc, value = _remove(doc, from_tokens, source)
    return _add(doc, tokens, value, path)


def _member(operation: dict[str, Any], name: str) -> Any:
    value = operation.get(name, _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"operation {operation.get('op')!r} requires {name!r}")
    if name in ("path", "from") and not isinstance(value, str):
        raise JsonPatchError(f"{name!r} must be a string")
    return value


def _array_index(token: str, length: int, path: str, allow_end: bool = False) -> int:
    if allow_end and token == "-":
        return length
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} in {path!r}")
    index = int(token)
    upper = length if allow_end else length - 1
    if index > upper:
        raise JsonPatchError(f"array index {index} out of range in {path!r}")
    return index


def _child(container: Any, token: str, path: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found in {path!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), path)]
    raise JsonPatchError(f"cannot traverse into scalar at {path!r}")


def _get(doc: Any, tokens: list[str], path: str) -> Any:
    for token in tokens:
        doc = _child(doc, token, path)
    return doc


def _add(doc: Any, tokens: list[str], value: Any, path: str) -> Any:
    if not tokens:
        return value
    parent = _get(doc, tokens[:-1], path)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(last, len(parent), path, allow_end=True), value)
    else:
        raise JsonPatchError(f"parent of {path!r} is not a container")
    return doc


def _remove(doc: Any, tokens: list[str], path: str) -> tuple[Any, Any]:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _get(doc, tokens[:-1], path)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"member {last!r} not found in {path!r}")
        return doc, parent.pop(last)
    if isinstance(parent, list):
        return doc, parent.pop(_array_index(last, len(parent), path))
    raise JsonPatchError(f"parent of {path!r} is not a container")


def _json_equal(left: Any, right: Any) -> bool:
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
    numbers = (int, float)
    if isinstance(left, numbers) and isinstance(right, numbers):
        return left == right
    return type(left) is type(right) and left == right
