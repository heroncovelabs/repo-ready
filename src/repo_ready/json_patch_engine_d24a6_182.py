"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document made of
dicts, lists and scalars.  The patch is atomic: every operation runs against
a private deep copy, so when any operation fails a :class:`JsonPatchError`
is raised and the caller's document is left exactly as it was.  On success
the patched copy is returned; the input is never mutated.

Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to
``/`` and ``~0`` to ``~`` and rejects any other use of ``~``.  Array indices
must be ``0`` or a decimal number without leading zeros; ``-`` (the slot
after the last element) is accepted only as the target of ``add``.  A value
cannot be moved into one of its own descendants.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any, Dict, List, Sequence

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised when a pointer is malformed or a patch operation cannot apply."""


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 pointer into its unescaped reference tokens."""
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


def _array_index(token: str, array: list, pointer: str, allow_end: bool) -> int:
    """Return the list index named by ``token``, validating its range."""
    if allow_end and token == "-":
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"pointer {pointer!r}: {token!r} is not a valid array index")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"pointer {pointer!r}: index {index} is out of range")
    return index


def _child(container: Any, token: str, pointer: str) -> Any:
    """Return the member of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"pointer {pointer!r}: member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, pointer, allow_end=False)]
    raise JsonPatchError(f"pointer {pointer!r}: cannot descend into a scalar value")


def _walk(document: Any, tokens: Sequence[str], pointer: str) -> Any:
    for token in tokens:
        document = _child(document, token, pointer)
    return document


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``.

    The document is only read, never modified.
    """
    return _walk(document, parse_pointer(pointer), pointer)


def _parent(document: Any, pointer: str):
    """Return ``(parent, last_token)`` for a non-root pointer."""
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("the document root has no parent")
    parent = _walk(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"pointer {pointer!r}: parent is not an object or array")
    return parent, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(token, parent, pointer, allow_end=True), value)
    return document


def _remove(document: Any, pointer: str) -> Any:
    """Remove the value at ``pointer`` and return it."""
    if pointer == "":
        raise JsonPatchError("cannot remove the document root")
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"pointer {pointer!r}: member {token!r} does not exist")
        return parent.pop(token)
    return parent.pop(_array_index(token, parent, pointer, allow_end=False))


def _replace(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"pointer {pointer!r}: member {token!r} does not exist")
        parent[token] = value
    else:
        parent[_array_index(token, parent, pointer, allow_end=False)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values, keeping booleans distinct from numbers."""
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
    both_numbers = isinstance(left, (int, float)) and isinstance(right, (int, float))
    return (both_numbers or type(left) is type(right)) and left == right


def _member(operation: Dict[str, Any], name: str, index: int) -> Any:
    value = operation.get(name, _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"operation {index}: missing required member {name!r}")
    return value


def _apply_operation(document: Any, operation: Any, index: int) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {index}: must be an object")
    op = _member(operation, "op", index)
    path = _member(operation, "path", index)
    if not isinstance(path, str):
        raise JsonPatchError(f"operation {index}: 'path' must be a string")

    if op == "add":
        return _add(document, path, copy.deepcopy(_member(operation, "value", index)))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(_member(operation, "value", index)))
    if op == "test":
        expected = _member(operation, "value", index)
        if not _json_equal(resolve_pointer(document, path), expected):
            raise JsonPatchError(f"operation {index}: test failed at {path!r}")
        return document
    if op in ("move", "copy"):
        source = _member(operation, "from", index)
        if not isinstance(source, str):
            raise JsonPatchError(f"operation {index}: 'from' must be a string")
        if op == "copy":
            return _add(document, path, copy.deepcopy(resolve_pointer(document, source)))
        source_tokens = parse_pointer(source)
        path_tokens = parse_pointer(path)
        if path_tokens == source_tokens:
            resolve_pointer(document, source)
            return document
        if path_tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(
                f"operation {index}: cannot move {source!r} into its own descendant {path!r}"
            )
        return _add(document, path, _remove(document, source))
    raise JsonPatchError(f"operation {index}: unknown op {op!r}")


def apply_patch(document: Any, patch: Sequence[Any]) -> Any:
    """Apply ``patch`` atomically and return the patched document.

    The input ``document`` is never modified.  If any operation fails, the
    partially patched working copy is discarded and :class:`JsonPatchError`
    is raised, so no change is visible to the caller.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        working = _apply_operation(working, operation, index)
    return working
