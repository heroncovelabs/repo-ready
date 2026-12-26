"""Apply RFC 6902 JSON Patch documents addressed by RFC 6901 JSON Pointers.

:func:`apply_patch` runs every operation (``add``, ``remove``, ``replace``,
``move``, ``copy`` and ``test``) against a deep copy of the input document.
The caller's document and patch are never mutated, and the patch is atomic:
if any operation fails, the working copy is discarded and a
:class:`JsonPatchError` is raised, so no partial result is ever observable.

Pointers are validated strictly: they must be empty or start with ``/``,
``~`` may only appear as ``~0`` (``~``) or ``~1`` (``/``), and array indices
must be ``0`` or a decimal without leading zeros.  ``-`` (one past the last
element) is only accepted as the target of ``add``.  A ``move`` whose
``from`` location is a proper prefix of its ``path`` is rejected, because a
value cannot be moved into one of its own children.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any, Dict, List

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or an operation cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> List[str]:
    """Split ``pointer`` into unescaped reference tokens (``""`` is the root)."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPointerError(f"pointer {pointer!r} has an invalid '~' escape")
    # ~1 must be decoded before ~0 so that "~01" becomes "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references in ``document`` without copying it."""
    return _resolve(document, parse_pointer(pointer))


def apply_patch(document: Any, patch: List[Dict[str, Any]]) -> Any:
    """Return a new document with ``patch`` applied; ``document`` is left untouched."""
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return working


def _apply_operation(document: Any, operation: Dict[str, Any]) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} requires member {member!r}")

    path = parse_pointer(operation["path"])
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        actual = _resolve(document, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(operation["from"])
    if op == "copy":
        return _add(document, path, copy.deepcopy(_resolve(document, source)))
    # move
    if path == source:
        _resolve(document, source)
        return document
    if path[: len(source)] == source:
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    return _add(document, path, _remove(document, source))


def _resolve(document: Any, tokens: List[str]) -> Any:
    current = document
    for depth, token in enumerate(tokens):
        if isinstance(current, dict):
            if token not in current:
                raise JsonPointerError(f"member {token!r} not found at {_format(tokens[:depth])!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(token, len(current), allow_end=False)]
        else:
            raise JsonPointerError(f"cannot traverse into scalar at {_format(tokens[:depth])!r}")
    return current


def _array_index(token: str, length: int, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return length
        raise JsonPointerError("'-' index is only valid as an add target")
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range for length {length}")
    return index


def _container(document: Any, tokens: List[str]) -> Any:
    parent = _resolve(document, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent {_format(tokens[:-1])!r} is not a container")
    return parent


def _add(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _container(document, tokens)
    if isinstance(parent, list):
        parent.insert(_array_index(tokens[-1], len(parent), allow_end=True), value)
    else:
        parent[tokens[-1]] = value
    return document


def _remove(document: Any, tokens: List[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _container(document, tokens)
    if isinstance(parent, list):
        return parent.pop(_array_index(tokens[-1], len(parent), allow_end=False))
    if tokens[-1] not in parent:
        raise JsonPointerError(f"member {tokens[-1]!r} not found at {_format(tokens[:-1])!r}")
    return parent.pop(tokens[-1])


def _replace(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _container(document, tokens)
    if isinstance(parent, list):
        parent[_array_index(tokens[-1], len(parent), allow_end=False)] = value
    elif tokens[-1] in parent:
        parent[tokens[-1]] = value
    else:
        raise JsonPointerError(f"member {tokens[-1]!r} not found at {_format(tokens[:-1])!r}")
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values; unlike ``==``, ``true`` never equals ``1``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _format(tokens: List[str]) -> str:
    return "".join("/" + token.replace("~", "~0").replace("/", "~1") for token in tokens)
