"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document built from
dicts, lists and scalars.  Patching is atomic: the operations run against a
deep copy of the document, so the caller's input is never mutated and, if any
operation fails, nothing is applied and :class:`JsonPatchError` is raised.

Pointers follow RFC 6901: ``""`` is the whole document, every other pointer
starts with ``/`` and each reference token is unescaped (``~1`` to ``/``, then
``~0`` to ``~``).  Any other ``~`` sequence is rejected.  Array indices must be
``0`` or a decimal number without leading zeros; ``-`` (one past the end) is
only accepted as the target of ``add``.

``test`` compares values with JSON semantics, so ``true`` never equals ``1``.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any, Dict, List, Sequence

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or an operation cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> List[str]:
    """Split ``pointer`` into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw):
            raise JsonPointerError(f"invalid escape sequence in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, array: list, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPointerError("'-' refers to a nonexistent array element")
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, allow_end=False)]
    raise JsonPointerError(f"cannot reference {token!r} inside a scalar value")


def _walk(document: Any, tokens: Sequence[str]) -> Any:
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to in ``document`` (not a copy)."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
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


def _add(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(token, parent, allow_end=True), value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to a scalar value")
    return document


def _remove(document: Any, tokens: List[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found")
        return parent.pop(token)
    if isinstance(parent, list):
        return parent.pop(_array_index(token, parent, allow_end=False))
    raise JsonPointerError(f"cannot remove {token!r} from a scalar value")


def _replace(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    _child(parent, token)
    if isinstance(parent, list):
        parent[int(token)] = value
    else:
        parent[token] = value
    return document


def _field(operation: Dict[str, Any], name: str) -> Any:
    value = operation.get(name, _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"operation {operation.get('op')!r} is missing {name!r}")
    return value


def _apply_operation(document: Any, operation: Dict[str, Any]) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("each operation must be an object")
    op = _field(operation, "op")
    tokens = parse_pointer(_field(operation, "path"))
    if op == "add":
        return _add(document, tokens, copy.deepcopy(_field(operation, "value")))
    if op == "remove":
        _remove(document, tokens)
        return document
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(_field(operation, "value")))
    if op == "move":
        source = parse_pointer(_field(operation, "from"))
        if source == tokens:
            _walk(document, source)
            return document
        if tokens[: len(source)] == source:
            raise JsonPatchError("cannot move a value into one of its own descendants")
        return _add(document, tokens, _remove(document, source))
    if op == "copy":
        source = parse_pointer(_field(operation, "from"))
        return _add(document, tokens, copy.deepcopy(_walk(document, source)))
    if op == "test":
        if not _json_equal(_walk(document, tokens), _field(operation, "value")):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    raise JsonPatchError(f"unknown operation {op!r}")


def apply_patch(document: Any, patch: Sequence[Dict[str, Any]]) -> Any:
    """Return ``document`` with ``patch`` applied, leaving the input untouched.

    The patch is applied all-or-nothing: if any operation fails, a
    :class:`JsonPatchError` is raised and no partial result is exposed.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result
