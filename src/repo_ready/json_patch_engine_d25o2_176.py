"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  Patching is atomic: every operation runs against a deep
copy of the input, so if any operation fails a :class:`JsonPatchError` is
raised and the caller's document is left exactly as it was.

JSON Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to
``/`` and ``~0`` to ``~`` and rejects any other ``~`` sequence.  Array indices
must be ``0`` or a decimal number without leading zeros; ``-`` (the position
after the last element) is accepted only as the target of ``add``.

Only the Python standard library is used.
"""

import copy
import re

_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")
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
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer):
    """Split a JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _ESCAPE_RE.search(raw):
            raise JsonPatchError(f"invalid escape sequence in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _list_index(container, token, allow_end):
    """Return the integer index ``token`` names in ``container``."""
    size = len(container)
    if token == "-":
        if allow_end:
            return size
        raise JsonPatchError("array index '-' is only valid for add")
    if not _INDEX_RE.match(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = size if allow_end else size - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range for length {size}")
    return index


def _child(container, token):
    """Return the member of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_list_index(container, token, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into {type(container).__name__} with {token!r}")


def _walk(document, tokens):
    """Return the value addressed by ``tokens`` without modifying anything."""
    current = document
    for token in tokens:
        current = _child(current, token)
    return current


def resolve_pointer(document, pointer):
    """Return the value at ``pointer`` in ``document`` (which is not mutated)."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left, right):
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
    return left == right


def _add(document, tokens, value):
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_list_index(parent, token, allow_end=True), value)
    else:
        raise JsonPatchError(f"parent of {token!r} is not an object or array")
    return document


def _remove(document, tokens):
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found")
        return parent.pop(token)
    if isinstance(parent, list):
        return parent.pop(_list_index(parent, token, allow_end=False))
    raise JsonPatchError(f"parent of {token!r} is not an object or array")


def _replace(document, tokens, value):
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found")
        parent[token] = value
    elif isinstance(parent, list):
        parent[_list_index(parent, token, allow_end=False)] = value
    else:
        raise JsonPatchError(f"parent of {token!r} is not an object or array")
    return document


def _apply_operation(document, operation):
    if not isinstance(operation, dict):
        raise JsonPatchError("each patch operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown operation {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op} operation is missing {member!r}")

    path = parse_pointer(operation["path"])
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_walk(document, path), operation["value"]):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(operation["from"])
    if op == "copy":
        return _add(document, path, copy.deepcopy(_walk(document, source)))
    if source == path:
        _walk(document, source)
        return document
    if path[: len(source)] == source:
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    return _add(document, path, _remove(document, source))


def apply_patch(document, patch):
    """Return ``document`` with ``patch`` applied; the input is never mutated.

    If any operation fails, :class:`JsonPatchError` is raised and no partial
    changes are visible to the caller.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from exc
    return result
