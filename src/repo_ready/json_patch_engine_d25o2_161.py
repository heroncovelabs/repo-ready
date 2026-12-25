"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The caller's document is never mutated: operations run
against a deep copy, so a failure in any operation discards every change made
by the earlier ones (atomic rollback) and the original stays untouched.

Pointers follow RFC 6901: ``""`` is the whole document, every other pointer
starts with ``/``, and reference tokens are unescaped with ``~1`` -> ``/``
then ``~0`` -> ``~``.  Any other ``~`` sequence is rejected.  Array indices
must be ``0`` or a decimal number without leading zeros; ``-`` (one past the
last element) is accepted only as the target of ``add``.

Every failure raises :class:`JsonPatchError`.  Only the Python standard
library is used.
"""

import copy
import re
from typing import Any, List, Mapping, Tuple

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_VALUE_OPS = ("add", "replace", "test")
_FROM_OPS = ("move", "copy")
_OPS = _VALUE_OPS + _FROM_OPS + ("remove",)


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
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE_RE.search(token):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references in ``document`` without mutating it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: List[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    If any operation fails, :class:`JsonPatchError` is raised and none of the
    patch's changes are visible; ``document`` itself is never modified.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position}: {exc}") from None
    return result


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _OPS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _member(operation, "path")
    if not isinstance(path, str):
        raise JsonPatchError("'path' must be a string")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_member(operation, "value")), path)
    if op == "remove":
        _, document = _remove(document, tokens, path)
        return document
    if op == "replace":
        value = copy.deepcopy(_member(operation, "value"))
        if not tokens:
            return value
        _, document = _remove(document, tokens, path)
        return _add(document, tokens, value, path)
    if op == "test":
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, _member(operation, "value")):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = _member(operation, "from")
    if not isinstance(source, str):
        raise JsonPatchError("'from' must be a string")
    source_tokens = parse_pointer(source)
    value = resolve_pointer(document, source)
    if op == "copy":
        return _add(document, tokens, copy.deepcopy(value), path)
    if source_tokens == tokens:
        return document
    if tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value, document = _remove(document, source_tokens, source)
    return _add(document, tokens, value, path)


def _member(operation: Mapping[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"{operation.get('op')!r} operation is missing {name!r}")
    return operation[name]


def _add(document: Any, tokens: List[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            index = _index(key, pointer)
            if index > len(parent):
                raise JsonPatchError(f"index {index} out of range at {pointer!r}")
            parent.insert(index, value)
    else:
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return document


def _remove(document: Any, tokens: List[str], pointer: str) -> Tuple[Any, Any]:
    """Remove the target and return ``(removed_value, document)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} not found at {pointer!r}")
        return parent.pop(key), document
    if isinstance(parent, list):
        index = _index(key, pointer)
        if index >= len(parent):
            raise JsonPatchError(f"index {index} out of range at {pointer!r}")
        return parent.pop(index), document
    raise JsonPatchError(f"parent of {pointer!r} is not a container")


def _parent(document: Any, tokens: List[str], pointer: str) -> Any:
    value = document
    for token in tokens[:-1]:
        value = _child(value, token, pointer)
    return value


def _child(value: Any, token: str, pointer: str) -> Any:
    if isinstance(value, dict):
        if token not in value:
            raise JsonPatchError(f"member {token!r} not found at {pointer!r}")
        return value[token]
    if isinstance(value, list):
        index = _index(token, pointer)
        if index >= len(value):
            raise JsonPatchError(f"index {index} out of range at {pointer!r}")
        return value[index]
    raise JsonPatchError(f"cannot traverse into a scalar at {pointer!r}")


def _index(token: str, pointer: str) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} at {pointer!r}")
    return int(token)


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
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
