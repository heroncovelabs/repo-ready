"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document made of
dicts, lists and scalars.  Patching is atomic: every operation runs against a
deep copy of the caller's document, so when any operation fails a
:class:`JsonPatchError` is raised and the caller's input is left exactly as it
was.  On success the patched copy is returned; the input is never mutated.

:func:`parse_pointer` splits a JSON Pointer into unescaped reference tokens
(``~1`` becomes ``/`` and ``~0`` becomes ``~``) and :func:`resolve_pointer`
walks a pointer through dicts and lists without modifying them.

Array indices must be ``0`` or a decimal number without leading zeros.  The
``-`` token (one past the last element) is only accepted as the final token of
an ``add`` target.  Missing parents, out-of-range indices and moving a value
into one of its own descendants are rejected.

Only the Python standard library is used.
"""

import copy
import re

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_BAD_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or an operation cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of ``pointer``.

    The empty string refers to the whole document and yields ``[]``.  Any
    other pointer must start with ``/``; ``~`` must be followed by ``0`` or
    ``1``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE.search(raw):
            raise JsonPointerError(f"invalid escape sequence in pointer: {pointer!r}")
        # Unescape ``~1`` first so ``~01`` becomes ``~1`` rather than ``/``.
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(array: list, token: str, *, allow_end: bool) -> int:
    """Return the list index named by ``token``.

    ``allow_end`` permits ``-`` and ``len(array)``, which name the position
    just past the last element (valid only as an ``add`` target).
    """
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPointerError("'-' does not refer to an existing array element")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index: {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range")
    return index


def _child(container, token: str):
    """Return the existing member of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPointerError(f"cannot reference {token!r} inside a scalar value")


def _walk(document, tokens: list[str]):
    """Return the value at ``tokens``; every step must already exist."""
    value = document
    for token in tokens:
        value = _child(value, token)
    return value


def resolve_pointer(document, pointer: str):
    """Return the value that ``pointer`` references inside ``document``."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left, right) -> bool:
    """Compare JSON values per RFC 6902 ``test`` semantics.

    Unlike ``==``, booleans never equal numbers (``True != 1``).
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _add(document, tokens: list[str], value):
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, key, allow_end=True), value)
    else:
        raise JsonPointerError(f"cannot add {key!r} to a scalar value")
    return document


def _remove(document, tokens: list[str]):
    """Remove the value at ``tokens``; return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found")
        return document, parent.pop(key)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(parent, key, allow_end=False))
    raise JsonPointerError(f"cannot remove {key!r} from a scalar value")


def _replace(document, tokens: list[str], value):
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_array_index(parent, key, allow_end=False)] = value
    else:
        raise JsonPointerError(f"cannot replace {key!r} inside a scalar value")
    return document


def _member(operation: dict, name: str):
    if name not in operation:
        raise JsonPatchError(f"{operation['op']!r} operation requires {name!r}")
    return operation[name]


def _apply_operation(document, operation):
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = operation.get("op")
    if op not in ("add", "remove", "replace", "move", "copy", "test"):
        raise JsonPatchError(f"unknown operation: {op!r}")
    tokens = parse_pointer(_member(operation, "path"))

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_member(operation, "value")))
    if op == "remove":
        return _remove(document, tokens)[0]
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(_member(operation, "value")))
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(_walk(document, tokens), expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(_member(operation, "from"))
    if op == "copy":
        return _add(document, tokens, copy.deepcopy(_walk(document, source)))
    if tokens == source:
        _walk(document, source)
        return document
    if tokens[: len(source)] == source:
        raise JsonPatchError("cannot move a value into one of its own descendants")
    document, value = _remove(document, source)
    return _add(document, tokens, value)


def apply_patch(document, patch: list):
    """Apply the RFC 6902 ``patch`` to ``document`` and return the result.

    Operations run in order on a deep copy of ``document``.  If any operation
    is malformed or fails, :class:`JsonPatchError` (or its subclass
    :class:`JsonPointerError`) is raised and no change is visible: the caller's
    ``document`` is never mutated.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result
