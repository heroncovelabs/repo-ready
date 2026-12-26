"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

:func:`apply_patch` applies a list of patch operations to a document and
returns a new document.  The caller's document and patch are never mutated:
the work happens on a deep copy, so when any operation fails the error is
raised and the original document is untouched (atomic rollback).

Supported operations are ``add``, ``remove``, ``replace``, ``move``,
``copy`` and ``test``.  Pointers follow RFC 6901: ``~1`` decodes to ``/``
and ``~0`` to ``~`` (in that order), a pointer must be empty or start with
``/``, and array indices must be canonical non-negative integers.  The
``-`` token addresses the position after the last array element and is only
valid for ``add``.

Errors are reported with :class:`JsonPatchError`, which carries the index of
the failing operation in ``op_index``.  Malformed inputs (a non-list patch,
an operation that is not a dict, unknown ``op``, missing members, or a
``path``/``from`` that is not a string) also raise :class:`JsonPatchError`.

Only the Python standard library is used; results are deterministic.
"""

import copy

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_OPS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class JsonPatchError(ValueError):
    """Raised for an invalid pointer, patch document or failed operation."""

    def __init__(self, message: str, op_index: int | None = None) -> None:
        super().__init__(message)
        self.op_index = op_index


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    The empty string addresses the whole document and yields ``[]``.
    Raises :class:`JsonPatchError` when ``pointer`` is not a string, does not
    start with ``/``, or contains an invalid escape (``~`` followed by
    anything other than ``0`` or ``1``).
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        tokens.append(_unescape(raw, pointer))
    return tokens


def _unescape(raw: str, pointer: str) -> str:
    out = []
    index = 0
    while index < len(raw):
        char = raw[index]
        if char != "~":
            out.append(char)
        elif index + 1 < len(raw) and raw[index + 1] == "1":
            out.append("/")
            index += 1
        elif index + 1 < len(raw) and raw[index + 1] == "0":
            out.append("~")
            index += 1
        else:
            raise JsonPatchError(f"invalid escape '~' in pointer {pointer!r}")
        index += 1
    return "".join(out)


def _escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _array_index(token: str, container: list, pointer: str, allow_end: bool) -> int:
    """Validate ``token`` as an array index into ``container``."""
    if token == "-":
        if allow_end:
            return len(container)
        raise JsonPatchError(f"'-' is not a valid index for reading: {pointer!r}")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _child(container, token: str, pointer: str, allow_end: bool = False):
    """Return ``(container, key)`` for ``token`` inside ``container``.

    ``key`` is a dict key or a validated list index.  For a dict the key may
    be absent; for a list the index must be in range (``allow_end`` permits
    the position one past the end, used by ``add``).
    """
    if isinstance(container, dict):
        return token
    if isinstance(container, list):
        return _array_index(token, container, pointer, allow_end)
    raise JsonPatchError(f"cannot descend into scalar at {pointer!r}")


def resolve_pointer(document, pointer: str):
    """Return the value that ``pointer`` addresses inside ``document``.

    Raises :class:`JsonPatchError` when any reference token does not exist.
    The returned value is the object itself, not a copy.
    """
    node = document
    for token in parse_pointer(pointer):
        key = _child(node, token, pointer)
        if isinstance(node, dict):
            if key not in node:
                raise JsonPatchError(f"path not found: {pointer!r}")
            node = node[key]
        else:
            node = node[key]
    return node


def _walk(document, tokens: list[str], pointer: str):
    """Return the node addressed by already-unescaped ``tokens``."""
    node = document
    for token in tokens:
        key = _child(node, token, pointer)
        if isinstance(node, dict):
            if key not in node:
                raise JsonPatchError(f"path not found: {pointer!r}")
        node = node[key]
    return node


def _parent_and_key(document, tokens: list[str], pointer: str):
    """Return ``(parent, last_token)`` for a non-empty ``tokens`` list."""
    if not tokens:
        raise JsonPatchError("operation cannot address the whole document here")
    parent = _walk(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return parent, tokens[-1]


def _op_add(document, tokens: list[str], pointer: str, value):
    if not tokens:
        return value
    parent, last = _parent_and_key(document, tokens, pointer)
    if isinstance(parent, dict):
        parent[last] = value
    else:
        parent.insert(_array_index(last, parent, pointer, allow_end=True), value)
    return document


def _op_remove(document, tokens: list[str], pointer: str):
    parent, last = _parent_and_key(document, tokens, pointer)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"path not found: {pointer!r}")
        return parent.pop(last)
    index = _array_index(last, parent, pointer, allow_end=False)
    return parent.pop(index)


def _op_replace(document, tokens: list[str], pointer: str, value):
    if not tokens:
        return value
    parent, last = _parent_and_key(document, tokens, pointer)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"path not found: {pointer!r}")
        parent[last] = value
    else:
        parent[_array_index(last, parent, pointer, allow_end=False)] = value
    return document


def _json_equal(left, right) -> bool:
    """Equality where booleans never equal numbers (JSON semantics)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if type(left) is not type(right):
        return False
    return left == right


def _check_not_descendant(from_pointer: str, from_tokens: list[str], path_tokens: list[str], path: str) -> None:
    if len(path_tokens) > len(from_tokens) and path_tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"cannot move {from_pointer!r} into its own descendant {path!r}")


def _apply_one(document, op: dict, index: int):
    """Apply one validated operation and return the new working document."""
    name = op["op"]
    path = op["path"]
    tokens = parse_pointer(path)
    if name == "add":
        return _op_add(document, tokens, path, copy.deepcopy(op["value"]))
    if name == "replace":
        return _op_replace(document, tokens, path, copy.deepcopy(op["value"]))
    if name == "remove":
        if not tokens:
            raise JsonPatchError("cannot remove the whole document")
        _op_remove(document, tokens, path)
        return document
    if name == "test":
        actual = _walk(document, tokens, path)
        if not _json_equal(actual, op["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    from_pointer = op["from"]
    from_tokens = parse_pointer(from_pointer)
    if name == "copy":
        value = copy.deepcopy(_walk(document, from_tokens, from_pointer))
        return _op_add(document, tokens, path, value)
    # name == "move"
    _check_not_descendant(from_pointer, from_tokens, tokens, path)
    if not from_tokens:
        raise JsonPatchError("cannot move the whole document")
    value = _op_remove(document, from_tokens, from_pointer)
    return _op_add(document, tokens, path, value)


def _validate_op(op, index: int) -> None:
    """Check the shape of one operation object before it is applied."""
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation must be an object, got {type(op).__name__}", index)
    name = op.get("op")
    if name not in _OPS:
        raise JsonPatchError(f"unknown or missing op {name!r}", index)
    if "path" not in op:
        raise JsonPatchError("operation is missing 'path'", index)
    required = {"add": ("value",), "replace": ("value",), "test": ("value",),
                "move": ("from",), "copy": ("from",)}.get(name, ())
    for member in required:
        if member not in op:
            raise JsonPatchError(f"{name} operation is missing {member!r}", index)
    if "from" in op and not isinstance(op["from"], str):
        raise JsonPatchError("'from' must be a string", index)


def apply_patch(document, patch):
    """Apply an RFC 6902 ``patch`` (a list of operations) to ``document``.

    Returns the patched document as a new object.  Neither ``document`` nor
    ``patch`` is mutated.  If any operation fails, :class:`JsonPatchError` is
    raised with ``op_index`` set to the failing position, and no partial
    result escapes (atomic rollback).

    Raises :class:`JsonPatchError` when ``patch`` is not a list or contains a
    malformed operation.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        _validate_op(op, index)
        try:
            working = _apply_one(working, op, index)
        except JsonPatchError as exc:
            exc.op_index = index
            raise
    return working
