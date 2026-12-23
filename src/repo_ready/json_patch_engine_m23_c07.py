"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document made of
dicts, lists and scalars, and returns the patched document.

Patching is atomic: every operation runs against a deep copy of the input,
so the caller's document is never mutated.  If any operation fails, a
:class:`JsonPatchError` is raised and no partial result escapes.

Pointers follow RFC 6901: ``""`` is the whole document, every other pointer
starts with ``/``, ``~1`` decodes to ``/`` and ``~0`` to ``~``; any other
``~`` sequence is rejected.  Array indices must be ``0`` or a decimal number
without leading zeros, and must lie within the array; the ``-`` token
(one past the end) is only accepted as the target of ``add``, ``move`` and
``copy``.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any, Dict, List, Sequence

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_END_TOKEN = "-"


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references in ``document`` without mutating it."""
    return _get(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: Sequence[Dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    Raises :class:`JsonPatchError` if any operation is malformed or fails;
    in that case none of the operations take effect.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position}: {exc}") from None
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    path = _member(operation, "path")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_member(operation, "value")), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        value = copy.deepcopy(_member(operation, "value"))
        if not tokens:
            return value
        _remove(document, tokens, path)
        return _add(document, tokens, value, path)
    if op == "move":
        source = _member(operation, "from")
        source_tokens = parse_pointer(source)
        if source_tokens == tokens:
            _get(document, tokens, path)
            return document
        if tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        value = _remove(document, source_tokens, source)
        return _add(document, tokens, value, path)
    if op == "copy":
        source = _member(operation, "from")
        value = copy.deepcopy(_get(document, parse_pointer(source), source))
        return _add(document, tokens, value, path)
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(_get(document, tokens, path), expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    raise JsonPatchError(f"unknown op {op!r}")


def _member(operation: Dict[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"{operation.get('op')!r} operation is missing {name!r}")
    return operation[name]


def _get(document: Any, tokens: List[str], pointer: str) -> Any:
    current = document
    for token in tokens:
        current = _child(current, token, pointer)
    return current


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"pointer {pointer!r}: member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_index(container, token, pointer, allow_end=False)]
    raise JsonPatchError(f"pointer {pointer!r}: cannot traverse into a scalar")


def _index(array: list, token: str, pointer: str, allow_end: bool) -> int:
    if token == _END_TOKEN:
        if allow_end:
            return len(array)
        raise JsonPatchError(f"pointer {pointer!r}: '-' is not a valid index here")
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"pointer {pointer!r}: invalid array index {token!r}")
    index = int(token)
    upper = len(array) if allow_end else len(array) - 1
    if index > upper:
        raise JsonPatchError(f"pointer {pointer!r}: array index {index} out of range")
    return index


def _parent(document: Any, tokens: List[str], pointer: str) -> Any:
    parent = _get(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"pointer {pointer!r}: parent is not an object or array")
    return parent


def _add(document: Any, tokens: List[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_index(parent, token, pointer, allow_end=True), value)
    return document


def _remove(document: Any, tokens: List[str], pointer: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"pointer {pointer!r}: member {token!r} not found")
        return parent.pop(token)
    return parent.pop(_index(parent, token, pointer, allow_end=False))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare values as JSON: booleans differ from numbers, order matters in arrays."""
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
    comparable = type(left) is type(right) or (
        isinstance(left, numbers) and isinstance(right, numbers)
    )
    return comparable and left == right
