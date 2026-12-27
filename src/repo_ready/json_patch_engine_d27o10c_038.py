"""Apply RFC 6902 JSON Patch documents with JSON Pointer (RFC 6901) paths.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  Patching is atomic: operations run against a private deep
copy, so when any operation fails a :class:`JsonPatchError` is raised and the
partially patched copy is discarded.  The caller's document and patch are
never mutated.

Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to ``/``
and ``~0`` to ``~`` and rejects any other use of ``~``.  Array indices must be
``0`` or a decimal number without leading zeros; ``-`` (one past the last
element) is accepted only as the target of ``add``.  Missing parents,
out-of-range indices and moving a location into one of its own descendants
are rejected.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any, List, Mapping, Sequence, Tuple

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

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
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> List[str]:
    """Split ``pointer`` into unescaped reference tokens.

    The empty string refers to the whole document and yields ``[]``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE_RE.search(token):
            raise JsonPointerError(f"pointer {pointer!r} has an invalid '~' escape")
    # ~1 must be decoded before ~0 so that "~01" becomes "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    return _get(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Return ``document`` with every operation of ``patch`` applied.

    Either all operations succeed or :class:`JsonPatchError` is raised and
    nothing observable changes; ``document`` itself is never modified.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from None
    return result


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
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
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "remove":
        return _remove(document, tokens, path)[0]
    if op == "replace":
        document, _ = _remove(document, tokens, path, allow_root=True)
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "test":
        actual = _get(document, tokens, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = operation["from"]
    source_tokens = parse_pointer(source)
    if op == "copy":
        value = copy.deepcopy(_get(document, source_tokens, source))
        return _add(document, tokens, value, path)
    # move
    if source_tokens == tokens:
        _get(document, source_tokens, source)
        return document
    if tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    document, value = _remove(document, source_tokens, source, allow_root=True)
    return _add(document, tokens, value, path)


def _get(document: Any, tokens: List[str], pointer: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPointerError(f"{pointer!r}: member {token!r} not found")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, pointer)]
        else:
            raise JsonPointerError(f"{pointer!r}: cannot descend into a scalar at {token!r}")
    return current


def _parent(document: Any, tokens: List[str], pointer: str) -> Tuple[Any, str]:
    parent = _get(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"{pointer!r}: parent is not an object or array")
    return parent, tokens[-1]


def _array_index(array: list, token: str, pointer: str, *, for_add: bool = False) -> int:
    if token == "-" and for_add:
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"{pointer!r}: invalid array index {token!r}")
    index = int(token)
    limit = len(array) if for_add else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"{pointer!r}: array index {index} out of range")
    return index


def _add(document: Any, tokens: List[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent, key = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    else:
        parent.insert(_array_index(parent, key, pointer, for_add=True), value)
    return document


def _remove(
    document: Any, tokens: List[str], pointer: str, *, allow_root: bool = False
) -> Tuple[Any, Any]:
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        if not allow_root:
            raise JsonPatchError("cannot remove the document root")
        return None, document
    parent, key = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"{pointer!r}: member {key!r} not found")
        return document, parent.pop(key)
    return document, parent.pop(_array_index(parent, key, pointer))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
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
