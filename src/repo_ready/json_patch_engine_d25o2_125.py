"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of patch operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The patch is atomic: operations run against a deep copy,
so if any operation fails a :class:`JsonPatchError` is raised and neither the
caller's document nor any partially patched state escapes.

Pointers are parsed by :func:`parse_pointer`, which rejects pointers that do
not start with ``/`` and ``~`` escapes other than ``~0`` (``~``) and ``~1``
(``/``).  Array indices must be ``0`` or digits without a leading zero; the
``-`` index (one past the end) is only accepted where RFC 6902 allows it, as
the target of an ``add`` (or the destination of ``move``/``copy``).
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_END_OF_ARRAY = "-"


class JsonPointerError(ValueError):
    """Raised for malformed pointers or pointers that do not resolve."""


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or one of its operations fails."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens (``""`` is the root)."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must start with '/': {pointer!r}")
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPointerError(f"invalid '~' escape in pointer: {pointer!r}")
    # ~1 must be decoded before ~0 so that "~01" becomes "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def escape_token(token: str) -> str:
    """Escape a single reference token for inclusion in a pointer."""
    return token.replace("~", "~0").replace("/", "~1")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document`` (not copied)."""
    current = document
    for token in parse_pointer(pointer):
        current = _child(current, token, pointer)
    return current


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    The caller's ``document`` is never mutated.  If any operation fails, a
    :class:`JsonPatchError` is raised and no partial result is returned.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except (JsonPointerError, JsonPatchError) as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from exc
    return result


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    path = _member(operation, "path")
    if op == "add":
        return _add(document, path, copy.deepcopy(_member(operation, "value")))
    if op == "remove":
        return _remove(document, path)
    if op == "replace":
        value = copy.deepcopy(_member(operation, "value"))
        if not parse_pointer(path):
            return value
        return _add(_remove(document, path), path, value)
    if op == "move":
        source = _member(operation, "from")
        if source == path:
            resolve_pointer(document, source)
            return document
        if _is_proper_prefix(parse_pointer(source), parse_pointer(path)):
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        value = resolve_pointer(document, source)
        document = _remove(document, source)
        return _add(document, path, value)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, _member(operation, "from")))
        return _add(document, path, value)
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(resolve_pointer(document, path), expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    raise JsonPatchError(f"unknown op: {op!r}")


def _member(operation: Mapping[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation is missing {name!r}")
    value = operation[name]
    if name in ("path", "from") and not isinstance(value, str):
        raise JsonPatchError(f"{name!r} must be a string")
    return value


def _add(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = resolve_pointer(document, _parent_pointer(pointer))
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == _END_OF_ARRAY:
            parent.append(value)
        else:
            parent.insert(_array_index(parent, key, pointer, allow_end=True), value)
    else:
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return document


def _remove(document: Any, pointer: str) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = resolve_pointer(document, _parent_pointer(pointer))
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found for {pointer!r}")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_array_index(parent, key, pointer, allow_end=False)]
    else:
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return document


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found for {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into a scalar at {token!r} for {pointer!r}")


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def _parent_pointer(pointer: str) -> str:
    return pointer[: pointer.rfind("/")]


def _is_proper_prefix(prefix: list[str], tokens: list[str]) -> bool:
    return len(prefix) < len(tokens) and tokens[: len(prefix)] == prefix


def _json_equal(left: Any, right: Any) -> bool:
    """Compare values by JSON semantics, so ``True`` never equals ``1``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right
