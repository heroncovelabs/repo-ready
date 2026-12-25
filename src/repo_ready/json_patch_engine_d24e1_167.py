"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a sequence of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document built from
dicts, lists and scalars.  Application is atomic: every operation runs
against a private deep copy, so if any operation fails a
:class:`JsonPatchError` is raised and the caller's document is left exactly as
it was.  On success the patched copy is returned; the input is never mutated.

Pointers follow RFC 6901: ``""`` is the whole document, every other pointer
starts with ``/`` and each reference token is unescaped by turning ``~1`` into
``/`` and then ``~0`` into ``~``.  A ``~`` followed by anything else is
invalid.  Array indices must be ``0`` or a decimal number without leading
zeros; ``-`` (one past the last element) is accepted only as the target of an
``add``.

Only the Python standard library is used.
"""

import copy

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a pointer or patch is invalid or cannot be applied."""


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
        index = raw.find("~")
        while index != -1:
            if raw[index + 1 : index + 2] not in ("0", "1"):
                raise JsonPatchError(f"invalid escape in pointer {pointer!r}")
            index = raw.find("~", index + 2)
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token, array, *, allow_end=False):
    """Return the list index named by ``token``, validating its range."""
    if token == "-" and allow_end:
        return len(array)
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _child(container, token):
    """Return the member of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container)]
    raise JsonPatchError(f"cannot traverse into scalar with token {token!r}")


def _walk(document, tokens):
    value = document
    for token in tokens:
        value = _child(value, token)
    return value


def resolve_pointer(document, pointer):
    """Return the value ``pointer`` refers to inside ``document``."""
    return _walk(document, parse_pointer(pointer))


def _parent(document, tokens):
    """Return the container holding the location named by ``tokens``."""
    parent = _walk(document, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError("parent of target location is not a container")
    return parent


def _add(document, tokens, value):
    if not tokens:
        return value
    parent = _parent(document, tokens)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(token, parent, allow_end=True), value)
    return document


def _remove(document, tokens):
    """Detach the value at ``tokens`` and return ``(document, value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found")
        return document, parent.pop(token)
    return document, parent.pop(_array_index(token, parent))


def _json_equal(left, right):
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


def _apply_operation(document, operation):
    if not isinstance(operation, dict):
        raise JsonPatchError("each operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown operation {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} operation requires {member!r}")
    tokens = parse_pointer(operation["path"])

    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, tokens)[0]
    if op == "replace":
        _walk(document, tokens)
        if not tokens:
            return copy.deepcopy(operation["value"])
        parent = _parent(document, tokens)
        key = tokens[-1] if isinstance(parent, dict) else _array_index(tokens[-1], parent)
        parent[key] = copy.deepcopy(operation["value"])
        return document
    if op == "test":
        if not _json_equal(_walk(document, tokens), operation["value"]):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document

    from_tokens = parse_pointer(operation["from"])
    if op == "copy":
        return _add(document, tokens, copy.deepcopy(_walk(document, from_tokens)))
    if tokens == from_tokens:
        _walk(document, tokens)
        return document
    if tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    document, value = _remove(document, from_tokens)
    return _add(document, tokens, value)


def apply_patch(document, patch):
    """Return ``document`` with ``patch`` applied, leaving the input untouched.

    Raises :class:`JsonPatchError` if any operation fails; in that case none
    of the patch takes effect.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position}: {exc}") from exc
    return working
