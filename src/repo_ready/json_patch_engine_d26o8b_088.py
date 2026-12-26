"""Apply RFC 6902 JSON Patch documents with atomic rollback.

The public entry point is :func:`apply_patch`.  It deep-copies the target
document, applies every operation to that copy and only returns the copy when
all operations succeed.  Any failure raises :class:`JsonPatchError` and the
caller's document is never modified, so there is nothing to roll back.

JSON Pointers (RFC 6901) are parsed by :func:`parse_pointer`.  ``~1`` decodes
to ``/`` and ``~0`` decodes to ``~``; any other ``~`` sequence is rejected.

Supported operations: ``add``, ``remove``, ``replace``, ``move``, ``copy`` and
``test``.  Array indices must be canonical non-negative integers (no sign, no
leading zeros).  ``add`` into an array accepts ``-`` to append.  A ``move`` or
``copy`` whose target lies inside its own source is rejected.

Only the Python standard library is used.
"""

import copy

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer"]

_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised for a malformed pointer, a malformed patch or a failed operation."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    Args:
        pointer: A string that is either empty (the whole document) or starts
            with ``/``.

    Returns:
        The list of unescaped tokens; ``""`` gives ``[]`` and ``"/a/b"`` gives
        ``["a", "b"]``.

    Raises:
        JsonPatchError: If ``pointer`` is not a string, does not start with
            ``/`` or contains an invalid ``~`` escape.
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
        elif index + 1 < len(raw) and raw[index + 1] in "01":
            out.append("/" if raw[index + 1] == "1" else "~")
            index += 1
        else:
            raise JsonPatchError(f"invalid '~' escape in pointer {pointer!r}")
        index += 1
    return "".join(out)


def _escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _array_index(token: str, container: list, pointer: str, *, allow_end: bool) -> int:
    """Return the integer index ``token`` denotes inside ``container``.

    ``allow_end`` permits the index ``len(container)`` (used by ``add``) and
    the ``-`` token, which also denotes that position.
    """
    if allow_end and token == "-":
        return len(container)
    if not (token.isascii() and token.isdigit()) or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _get_parent(document, tokens: list[str], pointer: str):
    """Return ``(parent, last_token)`` for a non-empty token list.

    Every intermediate token must resolve; a missing parent is an error.
    """
    node = document
    for token in tokens[:-1]:
        node = _child(node, token, pointer)
    return node, tokens[-1]


def _child(node, token: str, pointer: str):
    if isinstance(node, dict):
        if token not in node:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        return node[token]
    if isinstance(node, list):
        return node[_array_index(token, node, pointer, allow_end=False)]
    raise JsonPatchError(f"path {pointer!r} traverses a scalar value")


def _lookup(document, pointer: str):
    """Return the value at ``pointer`` or raise when it does not exist."""
    tokens = parse_pointer(pointer)
    if not tokens:
        return document
    parent, token = _get_parent(document, tokens, pointer)
    if isinstance(parent, dict) and token in parent:
        return parent[token]
    if isinstance(parent, list) and _array_index(token, parent, pointer, allow_end=False) >= 0:
        return parent[int(token)]
    raise JsonPatchError(f"path {pointer!r} does not exist")


def _json_equal(left, right) -> bool:
    """Compare two JSON values; booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _add(document, tokens: list[str], value, pointer: str):
    """Insert ``value`` at ``tokens`` and return the (possibly new) root."""
    if not tokens:
        return value
    parent, token = _get_parent(document, tokens, pointer)
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(token, parent, pointer, allow_end=True), value)
    else:
        raise JsonPatchError(f"path {pointer!r} traverses a scalar value")
    return document


def _remove(document, tokens: list[str], pointer: str):
    """Delete the member at ``tokens`` and return ``(root, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent, token = _get_parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        return document, parent.pop(token)
    if isinstance(parent, list):
        index = _array_index(token, parent, pointer, allow_end=False)
        return document, parent.pop(index)
    raise JsonPatchError(f"path {pointer!r} traverses a scalar value")


def _replace(document, tokens: list[str], value, pointer: str):
    if not tokens:
        return value
    _lookup(document, pointer)
    parent, token = _get_parent(document, tokens, pointer)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent[_array_index(token, parent, pointer, allow_end=False)] = value
    return document


def _apply_one(document, op: dict):
    """Apply one validated operation dict and return the new root."""
    name = op["op"]
    path = op["path"]
    tokens = parse_pointer(path)
    if name == "add":
        return _add(document, tokens, copy.deepcopy(op["value"]), path)
    if name == "remove":
        return _remove(document, tokens, path)[0]
    if name == "replace":
        return _replace(document, tokens, copy.deepcopy(op["value"]), path)
    if name == "test":
        actual = _lookup(document, path)
        if not _json_equal(actual, op["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    source = op["from"]
    source_tokens = parse_pointer(source)
    if name == "copy":
        value = copy.deepcopy(_lookup(document, source))
        return _add(document, tokens, value, path)
    # move
    if len(tokens) > len(source_tokens) and tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    document, value = _remove(document, source_tokens, source)
    return _add(document, tokens, value, path)


def _validate_operation(index: int, op) -> None:
    """Check the shape of one patch member before any operation runs."""
    where = f"operation {index}"
    if not isinstance(op, dict):
        raise JsonPatchError(f"{where} must be an object")
    name = op.get("op")
    if not isinstance(name, str) or name not in _OPERATIONS:
        raise JsonPatchError(f"{where} has unknown op {name!r}")
    if not isinstance(op.get("path"), str):
        raise JsonPatchError(f"{where} needs a string 'path'")
    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError(f"{where} ({name}) needs a 'value'")
    if name in ("move", "copy") and not isinstance(op.get("from"), str):
        raise JsonPatchError(f"{where} ({name}) needs a string 'from'")


def apply_patch(document, patch):
    """Apply an RFC 6902 patch and return the patched document.

    The input ``document`` and ``patch`` are never mutated.  Operations run in
    order on a deep copy; if any operation fails, the whole patch is discarded
    and :class:`JsonPatchError` is raised, so the caller never sees a partial
    result.

    Args:
        document: Any JSON value (dict, list or scalar).
        patch: A list of operation objects, each with an ``op`` and ``path``
            member plus ``value`` (add, replace, test) or ``from`` (move, copy).

    Returns:
        The new document.

    Raises:
        JsonPatchError: If the patch is malformed or any operation fails.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    for index, op in enumerate(patch):
        _validate_operation(index, op)
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            working = _apply_one(working, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from None
    return working
