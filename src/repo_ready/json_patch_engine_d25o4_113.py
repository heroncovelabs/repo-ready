"""Apply RFC 6902 JSON Patch documents addressed by RFC 6901 JSON Pointers.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document made of
dicts, lists and scalars.  The caller's document is never mutated: every
operation runs against a deep copy, and the copy is returned only when the
whole patch succeeds.  If any operation fails, :class:`JsonPatchError` is
raised and the partially patched copy is discarded, so a patch is applied
atomically or not at all.

Pointers are parsed by :func:`parse_pointer`: ``""`` addresses the whole
document, every other pointer must start with ``/``, and reference tokens
are unescaped with ``~1`` -> ``/`` before ``~0`` -> ``~``.  Any other use of
``~`` is rejected.  Array indices must be ``0`` or a decimal number without
leading zeros; ``-`` (the slot past the last element) is accepted only as
the target of ``add``, ``move`` and ``copy``.

``test`` compares values with JSON semantics: ``true`` is not ``1`` and
``1`` equals ``1.0``.

Only the Python standard library is used.
"""

import copy
import re

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised for a malformed patch, a bad pointer or a failed operation."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for token in pointer[1:].split("/"):
        if re.search(r"~(?![01])", token):
            raise JsonPatchError(f"invalid escape sequence in pointer {pointer!r}")
        tokens.append(token.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(array: list, token: str, pointer: str, *, allow_end: bool) -> int:
    """Return the list index named by ``token``, validating its range."""
    if token == "-" and allow_end:
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def _child(container, token: str, pointer: str):
    """Return the existing member of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found for pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into a scalar for pointer {pointer!r}")


def resolve_pointer(document, pointer: str):
    """Return the value ``pointer`` addresses in ``document`` without copying it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def _parent(document, pointer: str):
    """Return ``(parent container, last token)`` for a non-root pointer."""
    tokens = parse_pointer(pointer)
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of pointer {pointer!r} is not a container")
    return parent, tokens[-1]


def _add(document, pointer: str, value):
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    return document


def _remove(document, pointer: str):
    """Remove the target and return ``(document, removed value)``."""
    if pointer == "":
        raise JsonPatchError("cannot remove the whole document")
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found for pointer {pointer!r}")
        return document, parent.pop(token)
    return document, parent.pop(_array_index(parent, token, pointer, allow_end=False))


def _replace(document, pointer: str, value):
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found for pointer {pointer!r}")
        parent[token] = value
    else:
        parent[_array_index(parent, token, pointer, allow_end=False)] = value
    return document


def _move(document, source: str, target: str):
    source_tokens = parse_pointer(source)
    target_tokens = parse_pointer(target)
    if source_tokens == target_tokens:
        resolve_pointer(document, source)
        return document
    if target_tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {target!r}")
    document, value = _remove(document, source)
    return _add(document, target, value)


def _json_equal(left, right) -> bool:
    """Compare two JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _apply_operation(document, operation: dict):
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown operation {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} operation is missing {member!r}")

    path = operation["path"]
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "move":
        return _move(document, operation["from"], path)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, operation["from"]))
        return _add(document, path, value)
    if not _json_equal(resolve_pointer(document, path), operation["value"]):
        raise JsonPatchError(f"test failed at pointer {path!r}")
    return document


def apply_patch(document, patch: list):
    """Apply ``patch`` to ``document`` atomically and return the result.

    ``document`` is left untouched.  When any operation fails the whole patch
    is rolled back and :class:`JsonPatchError` names the failing operation.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position}: {exc}") from exc
    return working
