"""Apply RFC 6902 JSON Patch documents with atomic rollback.

Pointers follow RFC 6901: ``""`` names the whole document and every other
pointer is a sequence of ``/``-prefixed reference tokens, where ``~1`` decodes
to ``/`` and ``~0`` decodes to ``~`` (in that order).  Array indices must be
``0`` or a decimal number without leading zeros; ``-`` is accepted only as the
index of an ``add`` operation and means "append".

:func:`apply_patch` never mutates its inputs.  It works on a deep copy and
returns the patched copy, so a failure at any operation leaves the caller's
document untouched (atomic rollback).

Supported operations: ``add``, ``remove``, ``replace``, ``move``, ``copy`` and
``test``.  Every failure raises :class:`PatchError`, which records the index of
the failing operation and a message.  Only the standard library is used.
"""

import copy
import re

__all__ = ["PatchError", "parse_pointer", "apply_patch"]

OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")


class PatchError(ValueError):
    """Raised for malformed pointers, malformed patches and failed operations.

    Attributes:
        index: Position of the failing operation in the patch, or ``None``
            when the error concerns the patch as a whole or a pointer.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message)
        self.index = index


def parse_pointer(pointer: str) -> list[str]:
    """Return the decoded reference tokens of an RFC 6901 JSON Pointer.

    Args:
        pointer: A string that is empty or starts with ``/``.

    Returns:
        ``[]`` for the empty pointer, otherwise the unescaped tokens.

    Raises:
        PatchError: If ``pointer`` is not a string, does not start with ``/``,
            or contains a ``~`` that is not followed by ``0`` or ``1``.
    """
    if not isinstance(pointer, str):
        raise PatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw) or raw.endswith("~"):
            raise PatchError(f"invalid escape sequence in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, length: int, pointer: str, allow_end: bool) -> int:
    """Validate ``token`` as an array index for a list of ``length`` items."""
    if not _INDEX_RE.match(token):
        raise PatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise PatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _resolve_parent(document, tokens: list[str], pointer: str):
    """Return the container that holds the target of ``tokens``."""
    node = document
    for token in tokens[:-1]:
        if isinstance(node, dict):
            if token not in node:
                raise PatchError(f"missing path component {token!r} in {pointer!r}")
            node = node[token]
        elif isinstance(node, list):
            node = node[_array_index(token, len(node), pointer, allow_end=False)]
        else:
            raise PatchError(f"cannot traverse scalar at {token!r} in {pointer!r}")
    return node


def _get(document, pointer: str):
    """Return the value that ``pointer`` designates; it must exist."""
    tokens = parse_pointer(pointer)
    if not tokens:
        return document
    parent = _resolve_parent(document, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PatchError(f"missing path {pointer!r}")
        return parent[last]
    if isinstance(parent, list):
        return parent[_array_index(last, len(parent), pointer, allow_end=False)]
    raise PatchError(f"cannot traverse scalar at {last!r} in {pointer!r}")


def _add(document, pointer: str, value):
    """Insert ``value`` at ``pointer`` and return the (possibly new) document."""
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = _resolve_parent(document, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(last, len(parent), pointer, allow_end=True), value)
    else:
        raise PatchError(f"cannot add into scalar at {pointer!r}")
    return document


def _remove(document, pointer: str):
    """Delete the value at ``pointer`` and return ``(document, removed)``."""
    tokens = parse_pointer(pointer)
    if not tokens:
        raise PatchError("cannot remove the whole document")
    parent = _resolve_parent(document, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PatchError(f"missing path {pointer!r}")
        return document, parent.pop(last)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(last, len(parent), pointer, allow_end=False))
    raise PatchError(f"cannot remove from scalar at {pointer!r}")


def _strict_equal(left, right) -> bool:
    """Compare two JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _strict_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _strict_equal(left[key], right[key]) for key in left
        )
    return type(left) is type(right) and left == right


def _is_descendant(path: str, source: str) -> bool:
    """Return True when ``path`` lies strictly inside ``source``."""
    source_tokens = parse_pointer(source)
    path_tokens = parse_pointer(path)
    return len(path_tokens) > len(source_tokens) and path_tokens[: len(source_tokens)] == source_tokens


def _require_str(operation: dict, field: str, index: int) -> str:
    if field not in operation:
        raise PatchError(f"operation {index} missing '{field}'", index)
    value = operation[field]
    if not isinstance(value, str):
        raise PatchError(f"operation {index} '{field}' must be a string", index)
    return value


def _require_value(operation: dict, index: int):
    if "value" not in operation:
        raise PatchError(f"operation {index} missing 'value'", index)
    return operation["value"]


def _apply_one(document, operation, index: int):
    """Apply one operation, returning the new document."""
    if not isinstance(operation, dict):
        raise PatchError(f"operation {index} must be an object", index)
    op = operation.get("op")
    if not isinstance(op, str) or op not in OPERATIONS:
        raise PatchError(f"operation {index} has unknown op {op!r}", index)
    path = _require_str(operation, "path", index)

    if op == "add":
        return _add(document, path, copy.deepcopy(_require_value(operation, index)))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        value = copy.deepcopy(_require_value(operation, index))
        _get(document, path)
        if not parse_pointer(path):
            return value
        document, _ = _remove(document, path)
        return _add(document, path, value)
    if op == "test":
        expected = _require_value(operation, index)
        if not _strict_equal(_get(document, path), expected):
            raise PatchError(f"test failed at {path!r}", index)
        return document
    # move and copy both take a 'from' pointer.
    source = _require_str(operation, "from", index)
    if op == "copy":
        value = copy.deepcopy(_get(document, source))
        return _add(document, path, value)
    # move
    if source == path:
        _get(document, source)
        return document
    if _is_descendant(path, source):
        raise PatchError(f"cannot move {source!r} into its own descendant {path!r}", index)
    value = _get(document, source)
    document, _ = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document, patch):
    """Apply an RFC 6902 patch to a copy of ``document``.

    Args:
        document: A JSON-like value (dicts, lists, strings, numbers, booleans
            and ``None``).  It is never mutated.
        patch: A list of operation objects.  Each has an ``op`` member and a
            ``path`` pointer, plus ``value`` (add, replace, test) or ``from``
            (move, copy).

    Returns:
        The patched document as a new value.

    Raises:
        PatchError: If ``patch`` is not a list, an operation is malformed, a
            pointer is invalid, or any operation fails.  The caller's document
            is unchanged in every case.
    """
    if not isinstance(patch, list):
        raise PatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_one(result, operation, index)
        except PatchError as exc:
            if exc.index is None:
                raise PatchError(str(exc), index) from exc
            raise
    return result
