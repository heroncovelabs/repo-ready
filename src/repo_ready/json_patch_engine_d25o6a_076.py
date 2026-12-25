"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a sequence of ``add``, ``remove``, ``replace``,
``move``, ``copy`` and ``test`` operations atomically: the patch is applied
to a deep copy of the document, so if any operation fails a
:class:`JsonPatchError` is raised and nothing is changed.  The caller's
document and patch are never mutated; the patched document is returned.

JSON Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to
``/`` and ``~0`` to ``~`` (in that order) and rejects any other ``~`` escape.
Array index tokens must be ``0`` or a decimal number without leading zeros;
``-`` (the end of the array) is accepted only as the target of ``add``.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any, Dict, List, Sequence, Union

Container = Union[Dict[str, Any], List[Any]]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")

_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a pointer is invalid or a patch operation cannot be applied."""


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} contains an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document`` without copying it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: Sequence[Dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Either every operation succeeds or :class:`JsonPatchError` is raised and
    ``document`` is left exactly as it was.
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


def _apply_operation(document: Any, operation: Dict[str, Any]) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} requires member {member!r}")

    path = operation["path"]
    tokens = parse_pointer(path)
    if op == "add":
        return _add(document, tokens, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        return _replace(document, tokens, path, copy.deepcopy(operation["value"]))
    if op == "test":
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = operation["from"]
    source_tokens = parse_pointer(source)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, source))
        return _add(document, tokens, path, value)
    # move
    if source_tokens == tokens:
        resolve_pointer(document, source)
        return document
    if tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value = _remove(document, source_tokens, source)
    return _add(document, tokens, path, value)


def _add(document: Any, tokens: List[str], path: str, value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, path)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif token == "-":
        parent.append(value)
    else:
        parent.insert(_index(parent, token, path, allow_end=True), value)
    return document


def _remove(document: Any, tokens: List[str], path: str) -> Any:
    """Remove and return the value at ``tokens``; the root cannot be removed."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, path)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found at {path!r}")
        return parent.pop(token)
    return parent.pop(_index(parent, token, path))


def _replace(document: Any, tokens: List[str], path: str, value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, path)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found at {path!r}")
        parent[token] = value
    else:
        parent[_index(parent, token, path)] = value
    return document


def _parent(document: Any, tokens: List[str], path: str) -> Container:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, path)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {path!r} is not an object or array")
    return parent


def _child(value: Any, token: str, path: str) -> Any:
    if isinstance(value, dict):
        if token not in value:
            raise JsonPatchError(f"member {token!r} not found at {path!r}")
        return value[token]
    if isinstance(value, list):
        return value[_index(value, token, path)]
    raise JsonPatchError(f"cannot traverse into a scalar at {path!r}")


def _index(array: List[Any], token: str, path: str, allow_end: bool = False) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} at {path!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range at {path!r}")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right
