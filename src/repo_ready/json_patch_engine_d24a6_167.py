"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

A pointer is either the empty string (the whole document) or a sequence of
``/``-prefixed reference tokens.  Inside a token ``~1`` decodes to ``/`` and
``~0`` decodes to ``~``; any other use of ``~`` is rejected.

:func:`apply_patch` supports the six operations ``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``.  Operations run in order against
a deep copy of the input, so the patch is atomic: if any operation fails a
:class:`JsonPatchError` is raised, no partial result escapes and the caller's
document is never mutated.

Array tokens must be ``0`` or a decimal number without leading zeros that
addresses an existing element; ``add`` may additionally target the index equal
to the array length or ``-`` to append.  Every operation except ``add`` to the
document root requires the parent container to exist, and ``move`` refuses to
relocate a value into one of its own descendants.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any, List

__all__ = ["JsonPatchError", "parse_pointer", "resolve_pointer", "apply_patch"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised for malformed patches, invalid pointers and failed operations."""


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
        if _BAD_ESCAPE_RE.search(token):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    # Decode ~1 before ~0 so that "~01" becomes "~1" rather than "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def _array_index(array: list, token: str, allow_end: bool) -> int:
    """Return the list index for ``token``, validating it against ``array``."""
    if allow_end and token == "-":
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range for length {len(array)}")
    return index


def _child(container: Any, token: str) -> Any:
    """Return the member of ``container`` addressed by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPatchError(f"cannot reference {token!r} inside a scalar value")


def _walk(document: Any, tokens: List[str]) -> Any:
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` without modifying ``document``."""
    return _walk(document, parse_pointer(pointer))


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


def _add(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, token, allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add {token!r} inside a scalar value")
    return document


def _remove(document: Any, tokens: List[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} does not exist")
        return parent.pop(token)
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, token, allow_end=False))
    raise JsonPatchError(f"cannot remove {token!r} from a scalar value")


def _replace(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} does not exist")
        parent[token] = value
    elif isinstance(parent, list):
        parent[_array_index(parent, token, allow_end=False)] = value
    else:
        raise JsonPatchError(f"cannot replace {token!r} inside a scalar value")
    return document


def _require(operation: dict, member: str, index: int) -> Any:
    if member not in operation:
        raise JsonPatchError(f"operation {index} is missing {member!r}")
    return operation[member]


def _apply_operation(document: Any, operation: Any, index: int) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    op = _require(operation, "op", index)
    path = parse_pointer(_require(operation, "path", index))

    if op == "add":
        return _add(document, path, copy.deepcopy(_require(operation, "value", index)))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(_require(operation, "value", index)))
    if op == "test":
        expected = _require(operation, "value", index)
        if not _json_equal(_walk(document, path), expected):
            raise JsonPatchError(f"test operation {index} failed")
        return document
    if op == "move":
        source = parse_pointer(_require(operation, "from", index))
        if source == path:
            _walk(document, source)
            return document
        if path[: len(source)] == source:
            raise JsonPatchError(f"operation {index} moves a value into its own descendant")
        return _add(document, path, _remove(document, source))
    if op == "copy":
        source = parse_pointer(_require(operation, "from", index))
        return _add(document, path, copy.deepcopy(_walk(document, source)))
    raise JsonPatchError(f"operation {index} has unknown op {op!r}")


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply ``patch`` atomically and return the patched copy of ``document``.

    The input is never mutated; on any failure the error propagates and the
    working copy is discarded, leaving the caller's document as it was.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        result = _apply_operation(result, operation, index)
    return result
