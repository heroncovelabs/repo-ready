"""Apply RFC 6902 JSON Patch documents addressed by RFC 6901 JSON Pointers.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) and returns the patched
document.  Application is atomic: the operations run against a deep copy of
the input, so when any operation fails a :class:`JsonPatchError` is raised and
neither the caller's document nor the patch is changed.  Values taken from the
patch or copied within the document are deep-copied, so the result never
shares mutable state with the inputs.

Pointers
--------
A pointer is either ``""`` (the whole document) or a sequence of ``/``-prefixed
reference tokens in which ``~1`` stands for ``/`` and ``~0`` for ``~``.  Any
other use of ``~`` is rejected.  Array tokens must be ``0`` or a decimal number
without leading zeros; ``-`` (the slot after the last element) is accepted only
as the target of ``add``.  Every parent along a path must already exist.

Only the Python standard library is used.
"""

import copy
import re

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer"]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_REQUIRED_MEMBERS = {
    "add": ("value",),
    "remove": (),
    "replace": ("value",),
    "move": ("from",),
    "copy": ("from",),
    "test": ("value",),
}


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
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


def _array_index(container: list, token: str, pointer: str, *, allow_end: bool) -> int:
    """Return the list position named by ``token``, validating its range."""
    if allow_end and token == "-":
        return len(container)
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _child(node, token: str, pointer: str):
    """Return the value under ``token`` in ``node``, which must exist."""
    if isinstance(node, dict):
        if token not in node:
            raise JsonPatchError(f"member {token!r} not found in {pointer!r}")
        return node[token]
    if isinstance(node, list):
        return node[_array_index(node, token, pointer, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into a scalar in {pointer!r}")


def _resolve(document, tokens: list[str], pointer: str):
    """Return the value referenced by ``tokens``."""
    node = document
    for token in tokens:
        node = _child(node, token, pointer)
    return node


def _parent(document, tokens: list[str], pointer: str):
    """Return the container holding the last token; it must be a dict or list."""
    parent = _resolve(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not an object or array")
    return parent


def _add(document, tokens: list[str], pointer: str, value):
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_array_index(parent, tokens[-1], pointer, allow_end=True), value)
    return document


def _remove(document, tokens: list[str], pointer: str):
    """Remove and return the value at ``tokens``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        _child(parent, tokens[-1], pointer)
        return parent.pop(tokens[-1])
    return parent.pop(_array_index(parent, tokens[-1], pointer, allow_end=False))


def _replace(document, tokens: list[str], pointer: str, value):
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        _child(parent, tokens[-1], pointer)
        parent[tokens[-1]] = value
    else:
        parent[_array_index(parent, tokens[-1], pointer, allow_end=False)] = value
    return document


def _json_equal(left, right) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right


def _member(operation: dict, name: str, index: int):
    if name not in operation:
        raise JsonPatchError(f"operation {index} ({operation['op']}) is missing {name!r}")
    return operation[name]


def _apply_operation(document, operation, index: int):
    """Apply one operation to ``document`` (mutating it) and return the result."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    op = operation.get("op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"operation {index} has unknown op {op!r}")
    path = _member(operation, "path", index)
    tokens = parse_pointer(path)
    for name in _REQUIRED_MEMBERS[op]:
        _member(operation, name, index)

    if op == "add":
        return _add(document, tokens, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        return _replace(document, tokens, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_resolve(document, tokens, path), operation["value"]):
            raise JsonPatchError(f"operation {index} test failed at {path!r}")
        return document

    source = operation["from"]
    source_tokens = parse_pointer(source)
    if op == "copy":
        value = copy.deepcopy(_resolve(document, source_tokens, source))
        return _add(document, tokens, path, value)
    if source_tokens == tokens:
        _resolve(document, source_tokens, source)
        return document
    if source_tokens == tokens[: len(source_tokens)]:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value = _remove(document, source_tokens, source)
    return _add(document, tokens, path, value)


def apply_patch(document, patch: list) -> object:
    """Return ``document`` with every operation in ``patch`` applied.

    The input is never mutated.  If any operation is malformed or fails
    (including a failed ``test``), :class:`JsonPatchError` is raised and no
    partial result is exposed.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        result = _apply_operation(result, operation, index)
    return result
